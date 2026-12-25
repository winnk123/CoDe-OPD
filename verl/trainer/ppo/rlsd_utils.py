"""Load skill text and select task-specific privileged information."""

import json
import os
from typing import Dict, List, Optional

# Resolve skill assets relative to the installed source tree.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

VALID_TEACHER_SKILL_MODES = ("matched", "shuffled")


def resolve_skills_dir(skills_dir: str) -> str:
    """Resolve a possibly-relative skills_dir against the project root.

    Ray workers do not inherit the launcher's CWD, so a relative path like
    'skills/webshop' fails with FileNotFoundError. Anchor it to the project
    root so it works regardless of the worker's working directory.
    """
    if os.path.isabs(skills_dir):
        return skills_dir
    return os.path.join(_PROJECT_ROOT, skills_dir)


def load_skill_mapping(skills_dir: str) -> dict:
    mapping_path = os.path.join(skills_dir, "skill_mapping.json")
    with open(mapping_path, "r") as f:
        return json.load(f)


def load_skill_content(skills_dir: str, skill_mapping: dict) -> Dict[str, str]:
    """Load all skill markdown files into a dict keyed by skill name."""
    contents = {}
    for skill_name, filename in skill_mapping["skill_files"].items():
        filepath = os.path.join(skills_dir, filename)
        with open(filepath, "r") as f:
            contents[skill_name] = f.read().strip()
    return contents


class SkillProvider:
    """Loads and caches skill files, provides privileged info per task type.

    Everything is driven by skill_mapping.json:
      - skill_files: maps skill names to markdown filenames
      - task_to_skill: maps task type strings to skill names
      - task_keywords (optional): ordered list of (task_type -> keywords) for
        inferring task type from prompt text. Any matching keyword selects
        the corresponding skill; multiple skills can be combined.
    """

    def __init__(self, skills_dir: str, skill_all: bool = False, teacher_skill_mode: str = "matched"):
        if teacher_skill_mode not in VALID_TEACHER_SKILL_MODES:
            raise ValueError(
                f"teacher_skill_mode must be one of {VALID_TEACHER_SKILL_MODES}, got {teacher_skill_mode!r}"
            )
        self.skills_dir = resolve_skills_dir(skills_dir)
        self.skill_all = skill_all
        self.teacher_skill_mode = teacher_skill_mode
        self.skill_mapping = load_skill_mapping(self.skills_dir)
        self.skill_contents = load_skill_content(self.skills_dir, self.skill_mapping)
        self.task_to_skill = self.skill_mapping["task_to_skill"]
        # task_keywords: ordered dict of task_type -> list of keywords (all must match)
        self.task_keywords: Dict[str, List[str]] = self.skill_mapping.get("task_keywords", {})

        # Deterministic cyclic derangement over unique sorted task-specific skill names
        # (excludes general_skills), guaranteeing 0% self-match even when multiple task_types
        # alias the same skill file (e.g. ALFWorld pick_and_place / pick_two_obj_and_place).
        self._specific_skill_names: List[str] = sorted(
            k for k in self.skill_contents if k != "general_skills"
        )
        if len(self._specific_skill_names) >= 2:
            self._skill_derangement: Dict[str, str] = {
                name: self._specific_skill_names[(i + 1) % len(self._specific_skill_names)]
                for i, name in enumerate(self._specific_skill_names)
            }
        else:
            if self.teacher_skill_mode == "shuffled":
                raise ValueError(
                    "teacher_skill_mode='shuffled' requires at least 2 task-specific skills for a derangement."
                )
            self._skill_derangement = {}

        if self.skill_all:
            self._all_skills_text = self._build_all_skills_text()

    def _map_skill_name(self, mapped_name: Optional[str]) -> Optional[str]:
        if mapped_name is None:
            return None
        if self.teacher_skill_mode == "shuffled" and mapped_name in self._skill_derangement:
            return self._skill_derangement[mapped_name]
        return mapped_name

    def _build_all_skills_text(self) -> str:
        """Concatenate general_skills + all task-specific skills."""
        general = self.skill_contents.get("general_skills", "")
        parts = [general]
        for skill_name, content in self.skill_contents.items():
            if skill_name != "general_skills":
                parts.append(content)
        return "\n\n".join(parts)

    def _get_skill_text(self, task_type: Optional[str]) -> str:
        """Assemble general_skills + task-specific skill text."""
        general = self.skill_contents.get("general_skills", "")
        parts = [general]
        if task_type:
            mapped_name = self._map_skill_name(self.task_to_skill.get(task_type))
            if mapped_name and mapped_name in self.skill_contents:
                parts.append(self.skill_contents[mapped_name])
        return "\n\n".join(parts)

    def get_privileged_info(self, gamefile: str) -> str:
        """Return skills for a gamefile path (task type appears as substring)."""
        if self.skill_all:
            return self._all_skills_text
        matched_task = None
        for task_type in self.task_to_skill:
            if task_type in gamefile:
                matched_task = task_type
                break
        return self._get_skill_text(matched_task)

    def get_privileged_info_from_prompt(self, prompt_text: str) -> str:
        """Infer task type from prompt text using keyword rules from skill_mapping.json.

        Uses ``any`` matching: a task type is matched if ANY of its keywords
        appear in the prompt.  When multiple task types match, all of their
        skill texts are concatenated (general_skills is included only once).
        """
        if self.skill_all:
            return self._all_skills_text
        text_lower = prompt_text.lower()
        matched_tasks = []
        for task_type, keywords in self.task_keywords.items():
            if keywords and any(kw in text_lower for kw in keywords):
                matched_tasks.append(task_type)

        if not matched_tasks:
            return self._get_skill_text(None)

        general = self.skill_contents.get("general_skills", "")
        parts = [general]
        if self.teacher_skill_mode == "shuffled":
            matched_skills: List[str] = []
            for task_type in matched_tasks:
                mapped_name = self.task_to_skill.get(task_type)
                if mapped_name and mapped_name in self.skill_contents and mapped_name not in matched_skills:
                    matched_skills.append(mapped_name)
            non_matched = [s for s in self._specific_skill_names if s not in matched_skills]
            if matched_skills and non_matched:
                # Start cyclic walk immediately after matched_skills[0], picking only non-matched skills.
                n_all = len(self._specific_skill_names)
                start_pos = (self._specific_skill_names.index(matched_skills[0]) + 1) % n_all
                ordered_non_matched = [
                    self._specific_skill_names[(start_pos + offset) % n_all]
                    for offset in range(n_all)
                    if self._specific_skill_names[(start_pos + offset) % n_all] not in matched_skills
                ]
                chosen = ordered_non_matched[: min(len(matched_skills), len(ordered_non_matched))]
            else:
                chosen = [self._skill_derangement[s] for s in matched_skills if s in self._skill_derangement]
            for skill_name in chosen:
                parts.append(self.skill_contents[skill_name])
        else:
            for task_type in matched_tasks:
                mapped_name = self.task_to_skill.get(task_type)
                if mapped_name and mapped_name in self.skill_contents:
                    parts.append(self.skill_contents[mapped_name])
        return "\n\n".join(parts)

    def get_privileged_info_from_data_source(self, data_source: str, prompt_text: str) -> str:
        """Infer task type using data_source field and prompt content.

        Matching rules:
          - data_source == 'popqa' -> entity_attribute_lookup
          - data_source in ('nq', 'triviaqa') -> direct_retrieval
          - prompt contains 'which' + 'or' (without 'for') -> compare
          - data_source == 'hotpotqa' -> multi_hop_reasoning
          - data_source == 'text' (AlfWorld/Webshop parquet) -> prompt keyword matching
          - otherwise -> general skills only (unknown)
        """
        if self.skill_all:
            return self._all_skills_text

        task_type = None
        if data_source == "popqa":
            task_type = "entity_attribute_lookup"
        elif data_source in ("nq", "triviaqa"):
            task_type = "direct_retrieval"
        elif data_source == "hotpotqa":
            task_type = "multi_hop_reasoning"
        else:
            text_lower = prompt_text.lower()
            if "which" in text_lower and "or" in text_lower and "for" not in text_lower:
                task_type = "compare"
            elif data_source in ("2wikimultihopqa", "musique", "bamboogle"):
                task_type = "multi_hop_reasoning"

        if task_type is None and data_source == "text":
            return self.get_privileged_info_from_prompt(prompt_text)
        return self._get_skill_text(task_type)
