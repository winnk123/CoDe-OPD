"""Load skill text and select task-specific privileged information."""

import json
import os
from typing import Dict, List, Optional

# Resolve skill assets relative to the installed source tree.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

VALID_TEACHER_SKILL_MODES = ("matched", "shuffled", "filler")

# Neutral non-WebShop encyclopedia prose for length-matched filler teacher control.
# Strictly zero overlap with WebShop shopping instructions, UI buttons, or skill keywords.
NEUTRAL_FILLER_PARAGRAPHS: List[str] = [
    (
        "Continental river deltas form wherever sediment-laden freshwater channels meet a slower-moving "
        "coastal basin, gradually depositing sand, silt, and clay in layered lobes that shift over centuries. "
        "As distributary branches migrate laterally, older levees subside beneath tidal marshes while newly "
        "active channels extend seaward across shallow estuarine shelves. Hydrologists measure suspended load, "
        "salinity gradients, and seasonal discharge pulses to map how barrier islands stabilize shoreline profiles."
    ),
    (
        "Atmospheric refraction bends incoming starlight slightly toward the local zenith as photons pass "
        "from vacuum into progressively denser layers of dry nitrogen and oxygen. Near the astronomical horizon, "
        "the cumulative angular displacement reaches roughly thirty-four arcminutes, making celestial bodies "
        "appear marginally higher than their geometric positions. Observatories adjust telescope pointing tables "
        "using ambient barometric pressure, air temperature, and relative humidity logged at the dome aperture."
    ),
    (
        "Sedimentary limestone caves develop when rainwater absorbs carbon dioxide from soil pores, forming "
        "dilute carbonic acid that slowly dissolves fractures along horizontal bedding planes. Over tens of "
        "thousands of years, percolating groundwater widens hairline joints into branching phreatic conduits "
        "and vaulted chambers. When regional water tables drop, dripping mineral-rich films precipitate calcite "
        "speleothems whose growth bands preserve paleoclimate records of past rainfall intensity."
    ),
    (
        "Oceanic thermohaline circulation transports thermal energy across hemispheric basins through subtle "
        "density contrasts driven by cooling and brine rejection in high-latitude seas. Dense abyssal water "
        "masses sink along continental slopes and creep equatorward beneath warmer intermediate strata, taking "
        "centuries to complete a full overturning loop. Deep mooring arrays track potential temperature, "
        "dissolved oxygen, and acoustic current velocities to quantify basin-scale mixing rates."
    ),
    (
        "Alpine conifer forests exhibit distinct elevational zonation shaped by snowpack duration, winter "
        "wind exposure, and growing-season soil temperatures. Near the upper timberline, stunted krummholz "
        "stands grow horizontally along leeward rock ridges where drifting snow shields needles from desiccation. "
        "Dendrochronologists analyze annual ring widths and latewood cell density to reconstruct multi-century "
        "shifts in summer warmth and mountain moisture availability."
    ),
    (
        "Acoustic resonance in closed cylindrical pipes depends on boundary conditions at each end as well as "
        "the local speed of sound through the enclosed gas column. Longitudinal pressure waves reflect at rigid "
        "stops with phase preservation and at open ends with phase inversion, establishing discrete harmonic "
        "overtone series. Viscothermal damping along the inner wall slightly lowers resonant frequencies relative "
        "to idealized lossless wave predictions."
    ),
    (
        "Basaltic lava tubes originate when the exposed surface of a fast-flowing pahoehoe stream cools into a "
        "solid crust while molten magma continues moving underneath. Because solidified vesicular rock acts as "
        "an effective thermal insulator, internal lava retains low viscosity and travels many kilometers down "
        "gentle volcanic flanks before draining away to leave hollow subterranean tunnels. Field geologists trace "
        "collapsed skylight openings to chart historic eruptive pathways."
    ),
    (
        "Cartographic map projections inevitably balance trade-offs among area preservation, local angular "
        "conformity, and distance fidelity whenever a curved planetary ellipsoid is flattened onto a plane. "
        "Conformal cylindrical grids maintain true compass bearings over short segments while exaggerating "
        "polar territories, whereas equal-area sinusoidal and Mollweide grids preserve surface proportions at "
        "the expense of oblique shear near high-latitude margins."
    ),
    (
        "Glacial varves accumulate on the floors of proglacial lakes as paired seasonal laminae that record "
        "annual meltwater cycles. During spring and summer runoff, vigorous inflow currents carry coarse pale "
        "silt across the lakebed, while winter ice cover quiets the water column so fine dark clay particles "
        "settle slowly out of suspension. Counting successive light-and-dark couplets in sediment cores provides "
        "high-resolution chronologies of ice-sheet retreat."
    ),
    (
        "Tidal bores propagate upstream along funnel-shaped estuaries whenever an incoming spring tide meets "
        "a shallow, gently sloping river channel. Friction slows the leading edge of the flood wave while deeper "
        "water behind it advances faster, steepening the front into a breaking roller or train of smooth undular "
        "waves. Coastal engineers model channel bathymetry and river discharge to forecast bore amplitude and speed."
    ),
    (
        "Eolian sand dunes migrate downwind through saltation, a hopping transport process in which wind gusts "
        "lift quartz grains a few centimeters off the bed before gravity returns them to impact neighboring particles. "
        "Crescentic barchans form where sand supply is limited and winds blow steadily from one direction, whereas "
        "star dunes build pyramidal ridges under seasonally reversing wind regimes. Grain-size sorting along slip "
        "faces creates steeply inclined cross-bedding visible in ancient sandstone cliffs."
    ),
    (
        "High-altitude cirrus clouds consist almost entirely of hexagonal ice crystals nucleated at temperatures "
        "below minus forty degrees Celsius in the upper troposphere. Because thin ice layers transmit incoming "
        "shortwave solar radiation efficiently while absorbing and re-emitting outgoing longwave infrared radiation, "
        "their net radiative effect depends strongly on optical thickness, crystal habit, and solar zenith angle. "
        "Lidar ceilometers measure backscatter depolarization ratios to distinguish planar plates from hollow columns."
    ),
    (
        "Metamorphic foliation develops when buried crustal rocks undergo sustained differential stress and "
        "elevated temperatures deep within mountain belts. Platy silicate minerals such as muscovite, biotite, "
        "and chlorite recrystallize perpendicular to the principal compression axis, imparting planar cleavage "
        "that transitions progressively from fine-grained slate to glossy phyllite, coarse schist, and banded gneiss. "
        "Mineral assemblages serve as natural barometers and thermometers for reconstructing tectonic burial histories."
    ),
    (
        "Boreal peatlands sequester carbon over millennia because waterlogged, acidic, and oxygen-poor soils "
        "dramatically slow microbial decomposition of sphagnum moss and sedge litter. As partially decayed organic "
        "matter builds upward above the surrounding mineral terrain, raised bogs become solely rainwater-fed "
        "ecosystems with specialized nutrient-conserving flora. Peat cores preserve stratified pollen grains and "
        "microscopic volcanic tephra horizons useful for regional ecological dating."
    ),
    (
        "Planetary magnetic fields generated by convective dynamos in electrically conducting fluid cores deflect "
        "charged solar-wind particles into vast tear-shaped magnetospheres. Upstream of the magnetopause, supersonic "
        "plasma decelerates abruptly across a standing bow shock, heating ions and compressing interplanetary "
        "magnetic field lines. Magnetometer networks at high latitudes monitor geomagnetic substorms driven by "
        "dayside magnetic reconnection and nightside magnetotail current disruption."
    ),
    (
        "Karst springs emerge where subterranean conduits intersect valley floors or impermeable shale strata, "
        "producing abrupt surges in discharge following regional rainstorms. Dye-tracing experiments using benign "
        "fluorescent tracers reveal underground flow velocities, catchment divides, and residence-time distributions "
        "that differ markedly from surface watershed boundaries. Continuous conductivity loggers track how quickflow "
        "pulses displace older, mineral-equilibrated fissure water stored within the limestone matrix."
    ),
    (
        "Estuarine salt marshes buffer coastal lowlands by trapping suspended mud around dense cordgrass stems "
        "and dissipating incoming wind-wave energy across gently sloping vegetated flats. Tidal creeks branch "
        "dendritically through marsh platforms, delivering nutrients on flood tides and exporting organic detritus "
        "on ebb tides. Vertical accretion rates measured against feldspar marker horizons indicate whether marsh "
        "surfaces keep pace with gradual relative sea-level rise."
    ),
    (
        "Seismic surface waves travel along Earth's outer crust at lower speeds than compressional and shear body "
        "waves, yet their slower geometric spreading allows them to dominate distant seismograms. Dispersion occurs "
        "because longer-period surface waves sample deeper, faster mantle strata while shorter-period oscillations "
        "remain sensitive to shallower crustal layers. Geophysicists invert group and phase velocity dispersion "
        "curves across continental arrays to image lithospheric thickness and seismic anisotropy."
    ),
    (
        "Alluvial fans spread radially outward where steep mountain canyons exit abruptly onto wide, low-gradient "
        "piedmont basins. Sudden loss of channel confinement reduces flow competence, depositing poorly sorted "
        "boulders near the canyon apex and progressively finer gravel and sand toward the distal apron. Alternating "
        "debris-flow levees and braided sheetflood deposits build layered fan surfaces that shift whenever an "
        "incised feeder channel avulses during intense cloudbursts."
    ),
    (
        "Optical interference coatings on astronomical mirrors rely on alternating quarter-wave dielectric films "
        "whose refractive indices produce constructive reflection across targeted spectral bands. Thin-film vacuum "
        "deposition chambers monitor layer thickness with quartz crystal microbalances and narrowband transmittance "
        "sensors to hold uniformity within a few nanometers across meter-scale substrates. Careful thermal annealing "
        "relieves intrinsic film stress and reduces scattered stray light."
    ),
]


class FillerMatcher:
    """Build neutral non-WebShop filler text wrapped in the exact same
    ``[Privileged Skill Information]\\n{filler}\\n\\n`` prefix, matched to the exact
    token count of ``skill_text`` (asserting ``|tok_diff| <= 2`` on both prefix and full prompt).
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._base_words: List[str] = " ".join(NEUTRAL_FILLER_PARAGRAPHS).split()
        self._words: List[str] = list(self._base_words) * 8
        self._cache: Dict[int, str] = {}

    def _prefix_tok_len(self, body: str) -> int:
        prefix = f"[Privileged Skill Information]\n{body}\n\n"
        return len(self.tokenizer.encode(prefix, add_special_tokens=False))

    def _ensure_capacity(self, target_len: int) -> None:
        while self._prefix_tok_len(" ".join(self._words)) < target_len + 128:
            self._words.extend(self._base_words)

    def get_filler_text(self, target_skill_text: str) -> str:
        target_len = self._prefix_tok_len(target_skill_text)
        if target_len in self._cache:
            return self._cache[target_len]

        self._ensure_capacity(target_len)

        # Binary search for the largest word prefix with token length <= target_len
        lo, hi = 1, len(self._words)
        best_le_k = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            clen = self._prefix_tok_len(" ".join(self._words[:mid]))
            if clen <= target_len:
                best_le_k = mid
                lo = mid + 1
            else:
                hi = mid - 1

        cur_text = " ".join(self._words[:best_le_k]).strip()
        cur_len = self._prefix_tok_len(cur_text)

        # Step forward by single-token neutral words until exact token match (diff == 0)
        pad_cycle = ("and", "of", "in", "the", "to", "by", "as", "on", "at", "or")
        step_i = 0
        best_text = cur_text
        best_diff = abs(cur_len - target_len)
        while cur_len < target_len and step_i < 32:
            cand = f"{cur_text} {pad_cycle[step_i % len(pad_cycle)]}"
            clen = self._prefix_tok_len(cand)
            diff = abs(clen - target_len)
            if diff < best_diff:
                best_diff = diff
                best_text = cand
            cur_text = cand
            cur_len = clen
            step_i += 1
            if best_diff == 0:
                break

        if best_diff > 2:
            raise AssertionError(
                f"FillerMatcher failed to match target prefix len={target_len}: best_diff={best_diff}"
            )
        self._cache[target_len] = best_text
        return best_text

    def build_filler_prompt_str(self, skill_text: str, student_prompt_str: str):
        filler_text = self.get_filler_text(skill_text)
        filler_prompt = f"[Privileged Skill Information]\n{filler_text}\n\n{student_prompt_str}"
        teacher_prompt = f"[Privileged Skill Information]\n{skill_text}\n\n{student_prompt_str}"
        t_len = len(self.tokenizer.encode(teacher_prompt, add_special_tokens=False))
        f_len = len(self.tokenizer.encode(filler_prompt, add_special_tokens=False))
        tok_diff = f_len - t_len
        if abs(tok_diff) > 2:
            raise AssertionError(
                f"Full prompt filler tok_diff={tok_diff} exceeds +-2 (teacher={t_len}, filler={f_len})"
            )
        return filler_prompt, filler_text, tok_diff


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
