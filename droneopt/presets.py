"""Factory configurations for civil aircraft available from the Studio top bar."""

from collections.abc import Callable

from .config import FinConfig, JetConfig, JobConfig, Mission, PropellerConfig, TailConfig, WingletConfig
from .tail_design import AfterbodyTailConfig


def fpv_blended_pusher() -> JobConfig:
    """Create the 1.15 m FPV wing with a folding eight-inch pusher."""
    job = JobConfig(
        name="FPV Blended Pusher",
        mission=Mission(
            v_cruise=14, battery_wh=11.1 * 2.7, fixed_mass_kg=0.3319, altitude_m=0, skin_density_kg_m2=0.20
        ),
        tail=TailConfig(afterbody=AfterbodyTailConfig(enabled=True, notch_depth_m=0.008), wall_thickness_m=0.0005),
        winglets=WingletConfig(enabled=True),
        fins=FinConfig(enabled=True, height_m=0.1, root_chord_m=0.08),
        propeller=PropellerConfig(
            enabled=True,
            diameter_m=0.2032,
            motor_kv_rpm_per_volt=1280,
            folding=True,
            motor_mass_kg=0.06,
            prop_mass_kg=0.014,
            esc_mass_kg=0.02,
        ),
    )
    job.constraints.ar_min = 3.95
    _set_start(job, span=1.15, c0=0.44, r1=0.365 / 0.44, r2=0.29 / 0.365, r3=0.215 / 0.29, r4=0.14 / 0.215, reflex=1.5)
    return job


def endurance_twin_boom() -> JobConfig:
    """Create a two-metre endurance aircraft with a twin-boom H-tail."""
    job = JobConfig(
        name="Endurance Twin-Boom",
        tail=TailConfig(
            wall_thickness_m=0.0006,
            afterbody=AfterbodyTailConfig(
                enabled=True,
                architecture="twin_boom",
                empennage_type="h_tail",
                boom_spacing_m=0.46,
                boom_length_m=0.64,
                panel_span_m=0.49,
                length_m=0.19,
                base_width_m=0.05,
                base_height_m=0.05,
            ),
        ),
        propeller=PropellerConfig(enabled=True),
    )
    _set_start(job, span=2.0, c0=0.46, sweep_inner=9.0, sweep_outer=9.0, reflex=2.8)
    return job


def pure_glider() -> JobConfig:
    """Create an unpowered flying-wing glider."""
    job = JobConfig(name="Planeur Pur")
    job.set_propulsion_mode("none")
    _set_start(job, reflex=1.3)
    return job


def _set_start(job: JobConfig, **values: float) -> None:
    """Set the initial design without changing bounds or frozen variables."""
    for key, value in values.items():
        lo, hi, _, frozen = job.bounds_for(key)
        job.bounds[key] = [lo, hi, value, frozen]


def integrated_twin_edf() -> JobConfig:
    """Civil flying wing with two partially embedded electric ducted fans."""
    job = JobConfig(
        name="Drone à deux réacteurs intégrés",
        jet=JetConfig(
            enabled=True,
            subtype="edf",
            pair_spacing_m=0.18,
            dry_mass_kg=0.20,
            fuel_mass_kg=0,
            thrust_static_n=10,
            x_offset_m=0.01,
            z_offset_m=0.0,
            edf_constant_jet_power=True,
        ),
        winglets=WingletConfig(enabled=True),
    )
    job.set_propulsion_mode("jet")
    _set_start(job, reflex=1.8)
    return job


class _CivilPresets(dict[str, Callable[[], JobConfig]]):
    def __missing__(self, key: str) -> Callable[[], JobConfig]:
        """Keep old scripts working without listing the retired preset in Studio."""
        if key == "FPV Blended Pusher":
            return fpv_blended_pusher
        raise KeyError(key)


CIVIL_PRESETS = _CivilPresets(
    {
        "Drone à deux réacteurs intégrés": integrated_twin_edf,
        "Endurance Twin-Boom": endurance_twin_boom,
        "Planeur Pur": pure_glider,
    }
)


def stable_glider() -> JobConfig:
    """Target a static margin of 8 to 12 percent MAC on the glider."""
    job = pure_glider()
    job.name = "Planeur Pur Haute Stabilité"
    job.constraints.sm_min, job.constraints.sm_max = 0.08, 0.12
    _set_start(job, span=2.2, sweep_inner=16.0, sweep_outer=16.0, reflex=1.45)
    return job


def fast_reflex() -> JobConfig:
    """Initialize a compact 1.2 m wing at 24 m/s with 1.45 percent reflex."""
    job = JobConfig(name="Aile Volante Rapide à Profil Réflexe", mission=Mission(v_cruise=24))
    job.winglets = WingletConfig(enabled=True)
    _set_start(job, span=1.2, reflex=1.45)
    return job
