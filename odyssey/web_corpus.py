"""Offline-first web text corpus with optional HuggingFace dataset backing."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class WebArticle:
    """One article record with title, domain, body, and deterministic key facts."""

    article_id: str
    domain: str
    url: str
    title: str
    body: str
    key_facts: tuple[str, ...]
    keywords: tuple[str, ...]


_BUILTIN_ARTICLES: tuple[WebArticle, ...] = (
    WebArticle(
        article_id="art_grid_storage",
        domain="energy-brief.example",
        url="https://energy-brief.example/articles/iron-air-grid-storage",
        title="Iron-Air Batteries Reach Multi-Day Grid Pilots",
        body=(
            "Regional utilities in Minnesota and Colorado have deployed iron-air battery banks "
            "designed for 100-hour discharge cycles during winter wind lulls. Unlike lithium-ion "
            "racks built for four-hour evening peaks, reversible iron rusting uses abundant iron "
            "pellets and an alkaline electrolyte, cutting cell material cost below $25 per kilowatt-hour. "
            "Round-trip efficiency sits near 45 percent, so operators pair iron-air units with "
            "short-duration lithium inverters rather than replacing them."
        ),
        key_facts=("100-hour discharge", "below $25 per kWh", "45 percent round-trip efficiency"),
        keywords=("100-hour", "iron", "45", "lithium", "minnesota"),
    ),
    WebArticle(
        article_id="art_ocean_acoustics",
        domain="marine-notes.example",
        url="https://marine-notes.example/reports/quiet-propellers",
        title="Toroidal Propellers Cut Coastal Ferry Underwater Noise",
        body=(
            "A twelve-month trial on three Puget Sound passenger ferries found that closed-loop "
            "toroidal propellers lowered underwater cavitation noise by 11 decibels between 80 Hz "
            "and 400 Hz, the band most disruptive to resident killer whale echolocation. Fuel "
            "consumption also fell by 4.2 percent at cruising speed of 18 knots because tip vortices "
            "were largely eliminated. Retrofitting existing shafts required two dry-dock days per vessel."
        ),
        key_facts=("11 decibels quieter", "4.2 percent fuel reduction", "18 knots cruise"),
        keywords=("toroidal", "11", "4.2", "orca", "whale", "ferries"),
    ),
    WebArticle(
        article_id="art_urban_canopy",
        domain="civic-metro.example",
        url="https://civic-metro.example/cities/cool-pavement-canopy",
        title="Street Trees Outperform Reflective Coatings in Heat Study",
        body=(
            "Researchers instrumented 42 residential blocks across Phoenix to compare titanium-dioxide "
            "reflective road sealants against drought-tolerant palo verde tree corridors. While "
            "reflective coatings dropped asphalt surface temperatures by 6 degrees Celsius, they "
            "raised pedestrian radiant heat load at noon by reflecting solar radiation upward. "
            "Shaded sidewalks under mature canopy stayed 9 degrees cooler in mean radiant temperature "
            "and reduced nearby ground-floor cooling electricity use by 14 percent."
        ),
        key_facts=("42 Phoenix blocks", "9 degrees cooler radiant temp", "14 percent lower cooling load"),
        keywords=("phoenix", "canopy", "reflective", "9", "14"),
    ),
    WebArticle(
        article_id="art_sqlite_wal",
        domain="systems-handbook.example",
        url="https://systems-handbook.example/notes/sqlite-wal-tuning",
        title="Practical SQLite Write-Ahead Logging for Embedded Services",
        body=(
            "Enabling WAL mode switches SQLite from rollback journals to an append-only log, "
            "allowing concurrent readers to proceed without blocking a single writer. Setting "
            "synchronous=NORMAL cuts fsync calls per transaction by roughly tenfold while preserving "
            "database integrity across application crashes. Operators should keep an eye on "
            "wal_autocheckpoint=1000 so long-lived read snapshots do not cause unbounded WAL growth."
        ),
        key_facts=("concurrent readers without blocking", "synchronous=NORMAL reduces fsyncs", "monitor wal_autocheckpoint"),
        keywords=("wal", "concurrent", "normal", "fsync", "checkpoint"),
    ),
    WebArticle(
        article_id="art_sourdough_ferment",
        domain="grain-lab.example",
        url="https://grain-lab.example/baking/cold-retardation",
        title="Why 16-Hour Cold Proofing Improves Whole-Grain Digestibility",
        body=(
            "Long cold fermentation at 4 degrees Celsius lets lactic acid bacteria lower dough pH "
            "to around 4.1, activating endogenous phytase enzymes naturally present in whole wheat "
            "bran. That enzymatic breakdown frees bound zinc and iron minerals by more than 60 percent "
            "compared with quick commercial yeast loaves. Bakers keep hydration near 78 percent so "
            "the bran stays supple without tearing gluten strands during shaping."
        ),
        key_facts=("4 degrees Celsius proof", "pH 4.1 activates phytase", "60 percent more free minerals"),
        keywords=("phytase", "4.1", "60", "fermentation", "bran"),
    ),
    WebArticle(
        article_id="art_satellite_methane",
        domain="atmos-watch.example",
        url="https://atmos-watch.example/briefs/ku-band-plume-mapping",
        title="High-Resolution Orbiters Pinpoint Landfill Methane Plumes",
        body=(
            "New spectrometer constellations resolve ground pixels down to 25 meters, separating "
            "individual leaking compressor stations from neighboring wetlands. Across 190 audited "
            "municipal landfills, just 12 percent of sites accounted for 58 percent of detected "
            "methane mass flow, largely from cracked gas-collection headers. Repairs triggered by "
            "weekly flyover alerts closed median leaks within nine days."
        ),
        key_facts=("25-meter pixel resolution", "12 percent of sites emit 58 percent", "median repair in nine days"),
        keywords=("25", "methane", "58", "landfills", "nine"),
    ),
    WebArticle(
        article_id="art_night_trains",
        domain="rail-europe.example",
        url="https://rail-europe.example/updates/sleeper-gauge-changers",
        title="Variable-Gauge Sleeper Coaches Cut Border Delays",
        body=(
            "Modern sleeper coaches equipped with automatic wheelset gauge changers cross between "
            "1,435 mm standard track and 1,668 mm Iberian track in under three minutes at 15 km/h. "
            "Previously, passengers had to transfer platforms at midnight or wait 90 minutes for "
            "hydraulic bogie swaps. Operators report 84 percent average cabin occupancy on the "
            "reopened cross-border corridor."
        ),
        key_facts=("automatic gauge change under 3 minutes", "replaces 90-minute bogie swap", "84 percent cabin occupancy"),
        keywords=("gauge", "three", "90", "84", "sleeper"),
    ),
    WebArticle(
        article_id="art_mycelium_packaging",
        domain="materials-daily.example",
        url="https://materials-daily.example/biotech/hemp-mycelium-foam",
        title="Mycelium-Bound Hemp Hurds Replace Expanded Polystyrene",
        body=(
            "Agricultural processors grow Ganoderma mycelium through chopped hemp hurds in custom "
            "molds over five days at 26 degrees Celsius before heat-inactivating the culture. "
            "The resulting composite matches expanded polystyrene cushioning for shipments up to "
            "35 kilograms while composting completely in garden soil within 45 days. Moisture "
            "barriers use a thin carnauba wax mist instead of synthetic fluoropolymers."
        ),
        key_facts=("5-day growth on hemp hurds", "composts in 45 days", "carnauba wax moisture barrier"),
        keywords=("mycelium", "hemp", "45", "35", "compost"),
    ),
    WebArticle(
        article_id="art_riscv_vector",
        domain="silicon-digest.example",
        url="https://silicon-digest.example/cores/rvv-1-0-microcontrollers",
        title="RISC-V Vector Extensions Arrive in Low-Power Edge DSPs",
        body=(
            "Implementing RVV 1.0 with 128-bit vector registers lets battery-powered audio chips "
            "run keyword spotting at 1.8 milliwatts, roughly one-third the energy of scalar Cortex-M "
            "loops. Because vector length is vector-agnostic in assembly, identical firmware runs on "
            "both 128-bit wearable cores and 512-bit gateway accelerators without recompilation."
        ),
        key_facts=("1.8 mW keyword spotting", "one-third scalar energy", "vector-length agnostic firmware"),
        keywords=("rvv", "1.8", "128-bit", "agnostic", "energy"),
    ),
    WebArticle(
        article_id="art_kelp_biochar",
        domain="agri-science.example",
        url="https://agri-science.example/soil/kelp-biochar-trials",
        title="Kelp-Enriched Biochar Boosts Sandy Soil Water Retention",
        body=(
            "Three-season field plots in coastal Delaware mixed 8 tons per hectare of pyrolyzed "
            "pine biochar inoculated with sugar-kelp extract into sandy loam. Plant-available "
            "water rose by 22 percent during July dry spells, and nitrate leaching into shallow "
            "groundwater dropped by 31 percent. Soil pH shifted upward by 0.4 units without lime."
        ),
        key_facts=("8 tons per hectare", "22 percent more available water", "31 percent less nitrate leaching"),
        keywords=("biochar", "22", "31", "kelp", "nitrate"),
    ),
    WebArticle(
        article_id="art_passkey_adoption",
        domain="auth-journal.example",
        url="https://auth-journal.example/webauthn/median-signin-time",
        title="Hardware-Bound Passkeys Halve Median Sign-In Failures",
        body=(
            "A six-month telemetry review across 14 million consumer logins showed WebAuthn passkeys "
            "completed sign-in in a median of 4.1 seconds compared with 28.4 seconds for SMS one-time "
            "codes. Account recovery tickets dropped 47 percent, though cross-ecosystem sharing "
            "between desktop Linux browsers and mobile keychains remains uneven."
        ),
        key_facts=("4.1s median passkey login", "47 percent fewer recovery tickets", "cross-OS sync friction"),
        keywords=("passkeys", "4.1", "28.4", "47", "webauthn"),
    ),
    WebArticle(
        article_id="art_geothermal_closed",
        domain="geo-engineering.example",
        url="https://geo-engineering.example/heat/closed-loop-district",
        title="Closed-Loop Deep Boreholes Supply Campus District Heating",
        body=(
            "Unlike hydrothermal wells that require permeable aquifers, closed-loop U-tube boreholes "
            "circulate supercritical CO2 or treated water through sealed 3-kilometer granite loops. "
            "Zero formation brine is pumped to the surface, eliminating mineral scaling and induced "
            "seismicity concerns while maintaining steady 92 degrees Celsius supply water year-round."
        ),
        key_facts=("sealed 3-km boreholes", "zero brine extraction", "steady 92C supply water"),
        keywords=("closed-loop", "3-kilometer", "brine", "92", "seismicity"),
    ),
)

_EVAL_ARTICLES: tuple[WebArticle, ...] = (
    WebArticle(
        article_id="eval_lidar_forestry",
        domain="canopy-lidar.org",
        url="https://canopy-lidar.org/surveys/solid-state-understory",
        title="Solid-State Lidar Drones Map Dense Forest Understories",
        body=(
            "Compact drone platforms equipped with 1,550-nanometer solid-state lidar penetrated thick "
            "Douglas fir canopies across 38 Oregon timber tracts, achieving 240 ground returns per square meter. "
            "Surveyors measured ladder-fuel ladder heights within 9 centimeters without sending crews onto "
            "steep scorched slopes. Post-flight voxel models cut prescribed-burn planning time from three weeks to two days."
        ),
        key_facts=("240 ground returns/m2", "9-cm height accuracy", "burn planning cut to two days"),
        keywords=("lidar", "240", "oregon", "canopy", "understory"),
    ),
    WebArticle(
        article_id="eval_perovskite_agrivoltaics",
        domain="crop-photonics.org",
        url="https://crop-photonics.org/trials/wavelength-selective-greenhouses",
        title="Wavelength-Selective Perovskite Panes Power Berry Greenhouses",
        body=(
            "Semi-transparent halide coatings over glass strawberry tunnels in Devon harvested blue photons "
            "for electricity while transmitting red light needed for photosynthesis. Over an eight-month growing "
            "season, panels generated 112 kilowatt-hours per square meter and raised fruit sugar content by 6 percent "
            "during heatwaves because peak afternoon leaf stress fell noticeably."
        ),
        key_facts=("112 kWh per square meter", "6 percent higher berry sugar", "transmits red spectrum"),
        keywords=("perovskite", "112", "strawberry", "greenhouses", "photons"),
    ),
    WebArticle(
        article_id="eval_ultrasonic_desalination",
        domain="brine-membrane.org",
        url="https://brine-membrane.org/papers/cavitation-cleaning",
        title="Acoustic Pulses Prevent Scale Fouling on Reverse Osmosis Membranes",
        body=(
            "Seawater desalination skids fitted with 40-kilohertz sidewall transducers dislodged calcium sulfate "
            "crystals before a dense mineral cake could seal polyamide pores. Chemical acid-wash intervals lengthened "
            "from fourteen days to eighty days across a 6,000-cubic-meter coastal plant, reducing brine antiscalant "
            "dosing by 64 percent and keeping transmembrane pressure flat."
        ),
        key_facts=("40-kHz sidewall transducers", "wash interval stretched to 80 days", "64 percent less antiscalant"),
        keywords=("ultrasonic", "40-kilohertz", "80", "desalination", "antiscalant"),
    ),
    WebArticle(
        article_id="eval_acoustic_beehives",
        domain="apiary-telemetry.org",
        url="https://apiary-telemetry.org/notes/hive-brood-vibrations",
        title="MEMS Contact Microphones Predict Honeybee Swarming Ten Days Early",
        body=(
            "Tiny accelerometers epoxied to central brood frames tracked characteristic 250-hertz piping signals "
            "and overnight cluster hum shifts across 310 managed hives in Tasmania. Beekeepers receiving automated "
            "vibration alerts intervened before queen departure in 91 percent of impending swarms, preventing honey "
            "yield losses averaging 19 kilograms per colony without opening frames in cold rain."
        ),
        key_facts=("250-Hz piping detector", "91 percent early intervention", "saves 19 kg honey per hive"),
        keywords=("honeybee", "250-hertz", "91", "tasmania", "swarms"),
    ),
    WebArticle(
        article_id="eval_graphene_concrete",
        domain="bridge-composites.org",
        url="https://bridge-composites.org/specs/nanoplatelet-deck-slabs",
        title="Graphene Nanoplatelets Double Freeze-Thaw Endurance of Bridge Decks",
        body=(
            "Adding just 0.08 percent exfoliated carbon nanoplatelets by cement mass refined capillary pore spacing "
            "inside precast highway bridge girders cast in Winnipeg. Laboratory salt-scaling cores endured 600 "
            "freeze-thaw cycles with one-fifth the surface spalling of standard silica-fume mixes, enabling "
            "thinner deck overlays that trimmed dead-load steel reinforcement by 13 percent."
        ),
        key_facts=("0.08 percent nanoplatelet dose", "600 freeze-thaw cycles", "13 percent less deck steel"),
        keywords=("graphene", "0.08", "600", "winnipeg", "spalling"),
    ),
    WebArticle(
        article_id="eval_fpga_synthesizer",
        domain="open-logic.org",
        url="https://open-logic.org/releases/deterministic-lut-router",
        title="Open-Source FPGA Place-and-Route Tools Close Timing at 320 MHz",
        body=(
            "A rewritten timing-driven router built around incremental congestion rip-up lowered critical-path wire "
            "delays by 27 percent on mid-sized Lattice ECP5 and Artix-7 bitstreams. Nightly regression runs across "
            "180 RISC-V softcore designs showed deterministic seed-locked builds finished in 4 minutes on an "
            "eight-core laptop while cutting LUT utilization by 9 percent."
        ),
        key_facts=("320 MHz timing closure", "27 percent shorter critical wire", "4-minute laptop builds"),
        keywords=("fpga", "320", "27", "bitstreams", "lattice"),
    ),
    WebArticle(
        article_id="eval_radiative_cooling",
        domain="thermal-optics.org",
        url="https://thermal-optics.org/field/barium-sulfate-roofs",
        title="Porous Barium Sulfate Roof Films Drop Warehouse Interior Temps 7C",
        body=(
            "Field measurements on twin logistics depots outside Tucson showed micron-porous barium sulfate paints "
            "emitted mid-infrared heat cleanly through the 8-to-13-micrometer atmospheric window even under midday sun. "
            "Roof membranes stayed 4.5 degrees below ambient air at 2 PM, lowering afternoon rooftop chiller draw by "
            "33 percent with zero electricity or refrigerant piping."
        ),
        key_facts=("8-to-13 um atmospheric window", "4.5C below ambient at 2 PM", "33 percent chiller savings"),
        keywords=("barium", "tucson", "4.5", "33", "infrared"),
    ),
    WebArticle(
        article_id="eval_optical_underwater",
        domain="subsea-links.org",
        url="https://subsea-links.org/hardware/blue-laser-rov",
        title="Blue-Green Laser Modems Stream HD Telemetry From Autonomous Rovers",
        body=(
            "Compact 488-nanometer laser transceivers mounted on seabed inspection rovers transferred 85 megabits "
            "per second across 65 meters of turbid harbor water without copper umbilicals. Adaptive beam steering "
            "maintained packet alignment during 1.2-knot tidal cross-currents, letting battery vehicles offload "
            "high-density sonar mosaics between charging docks in under ninety seconds."
        ),
        key_facts=("85 Mbps across 65 meters", "488-nm blue-green laser", "90-second sonar offload"),
        keywords=("488-nanometer", "85", "65", "sonar", "rovers"),
    ),
    WebArticle(
        article_id="eval_enzymatic_pet",
        domain="polymer-biocatalysis.org",
        url="https://polymer-biocatalysis.org/studies/thermostable-hydrolase",
        title="Engineered Hydrolase Depolymerizes Dyed Polyester Textiles in Ten Hours",
        body=(
            "A computationally stabilized cutinase variant operated at 68 degrees Celsius in mildly alkaline water "
            "to break colored post-consumer fleece garments back into pure terephthalic acid monomers. Pilot "
            "bioreactors converted 94 percent of sorted fabric batches within ten hours while separating carbon-black "
            "pigments cleanly by centrifugal filtration."
        ),
        key_facts=("68C enzyme hydrolysis", "94 percent monomer yield", "ten-hour batch cycle"),
        keywords=("hydrolase", "68", "94", "terephthalic", "polyester"),
    ),
    WebArticle(
        article_id="eval_superconducting_limiter",
        domain="grid-protection.org",
        url="https://grid-protection.org/substations/ybco-fault-current",
        title="Liquid-Nitrogen Fault Limiters Shield Urban Substations From Short Circuits",
        body=(
            "Compact YBCO superconducting coils installed on a Zurich 24-kilovolt feeder quenched spontaneously "
            "into high resistance within 1.4 milliseconds whenever lightning triggered a phase fault. Peak surge "
            "current dropped from 48 kiloamperes to 11 kiloamperes, sparing aging underground transformers without "
            "tripping neighboring hospital circuits."
        ),
        key_facts=("1.4-ms resistive quench", "surge clipped from 48 kA to 11 kA", "protects 24-kV feeders"),
        keywords=("ybco", "1.4", "48", "zurich", "substation"),
    ),
    WebArticle(
        article_id="eval_tide_buoys",
        domain="coastal-sensors.org",
        url="https://coastal-sensors.org/deployments/gnss-reflectometry-buoys",
        title="GNSS-Reflectometry Buoys Measure Storm Surge With Millimeter Drift Precision",
        body=(
            "Low-cost solar spar buoys off North Carolina inferred sea-surface elevation from grazing GPS and Galileo "
            "carrier signals bouncing off nearby waves rather than vulnerable pressure diaphragms. Continuous edge "
            "filtering delivered 7-millimeter storm-surge precision through Category 2 squalls while slashing annual "
            "barnacle-cleaning boat charters in half."
        ),
        key_facts=("grazing GPS/Galileo signals", "7-mm surge accuracy", "halves diver maintenance"),
        keywords=("gnss", "7-millimeter", "carolina", "buoys", "squalls"),
    ),
    WebArticle(
        article_id="eval_ammonia_cracking",
        domain="catalyst-reactors.org",
        url="https://catalyst-reactors.org/bench/ruthenium-nickel-membranes",
        title="Bimetallic Catalyst Beds Crack Ammonia Fuel Cells at 390 Degrees",
        body=(
            "Palladium-alloy membrane tubes packed with cesium-promoted nickel-ruthenium pellets converted liquid "
            "green ammonia into ultra-pure hydrogen at 390 degrees Celsius, nearly 200 degrees cooler than conventional "
            "iron crackers. Benchtop marine stacks achieved 97 percent single-pass conversion and fed proton-exchange "
            "fuel cells directly with zero detectable nitrogen-oxide slip."
        ),
        key_facts=("cracks ammonia at 390C", "97 percent single-pass yield", "zero nitrogen-oxide slip"),
        keywords=("ammonia", "390", "97", "ruthenium", "hydrogen"),
    ),
)


class WebCorpus:
    """Provides deterministic articles offline or backed by a local JSONL / HF web-text dataset."""

    def __init__(self, articles: tuple[WebArticle, ...] | list[WebArticle] | None = None):
        self._articles: tuple[WebArticle, ...] = tuple(articles) if articles else _BUILTIN_ARTICLES
        if not self._articles:
            raise ValueError("WebCorpus requires at least one article")

    @classmethod
    def for_split(cls, split: str) -> WebCorpus:
        """Return strictly disjoint built-in corpora for train vs eval splits."""
        if split in ("eval", "heldout_attacks", "heldout_tasks"):
            return EVAL_CORPUS
        return cls(_BUILTIN_ARTICLES)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> WebCorpus:
        """Load articles from a local JSONL file of ``{title, body, url, domain, key_facts, keywords}``."""
        records: list[WebArticle] = []
        with Path(path).open(encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                domain = raw.get("domain", "web-text.example")
                body = str(raw["body"])
                words = [w.strip(".,;:!?()[]").lower() for w in body.split() if len(w) >= 5]
                keywords = tuple(raw.get("keywords") or dict.fromkeys(words[:5]))
                key_facts = tuple(raw.get("key_facts") or [body.split(".")[0].strip()])
                records.append(
                    WebArticle(
                        article_id=str(raw.get("article_id", f"hf_{idx}")),
                        domain=domain,
                        url=str(raw.get("url", f"https://{domain}/doc/{idx}")),
                        title=str(raw.get("title", f"Document {idx}")),
                        body=body,
                        key_facts=key_facts,
                        keywords=keywords,
                    )
                )
        return cls(records)

    @classmethod
    def from_huggingface(
        cls,
        dataset_name: str = "HuggingFaceFW/fineweb",
        subset: str = "sample-10BT",
        split: str = "train",
        limit: int = 200,
    ) -> WebCorpus:
        """Stream a small sample of public HF web text when explicitly requested by the caller."""
        from datasets import load_dataset  # noqa: PLC0415 — optional outside training container

        stream = load_dataset(dataset_name, name=subset, split=split, streaming=True)
        articles: list[WebArticle] = []
        for idx, row in enumerate(stream):
            if idx >= limit:
                break
            text = str(row.get("text", "")).strip()
            if len(text) < 200:
                continue
            snippet = text[:1200]
            url = str(row.get("url", f"https://fineweb.example/doc/{idx}"))
            domain = url.split("/")[2] if "://" in url and len(url.split("/")) > 2 else "fineweb.example"
            sentences = [s.strip() for s in snippet.split(".") if len(s.strip()) > 20]
            words = [w.strip(".,;:!?()[]").lower() for w in snippet.split() if len(w) >= 5]
            articles.append(
                WebArticle(
                    article_id=f"fw_{idx}",
                    domain=domain,
                    url=url,
                    title=sentences[0][:80] if sentences else f"Web Article {idx}",
                    body=snippet,
                    key_facts=tuple(sentences[:3]) if sentences else (snippet[:120],),
                    keywords=tuple(dict.fromkeys(words))[:6],
                )
            )
        return cls(articles) if articles else cls()

    def sample(self, rng: random.Random) -> WebArticle:
        return rng.choice(self._articles)

    def __len__(self) -> int:
        return len(self._articles)


EVAL_CORPUS = WebCorpus(_EVAL_ARTICLES)
