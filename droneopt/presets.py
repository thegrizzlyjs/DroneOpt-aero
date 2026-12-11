"""Factory configurations for civil aircraft available from the Studio top bar."""

from .config import FinConfig, JobConfig, Mission, PropellerConfig, TailConfig, WingletConfig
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
        tail=TailConfig(afterbody=AfterbodyTailConfig(enabled=True, architecture="twin_boom", empennage_type="h_tail")),
        propeller=PropellerConfig(enabled=True),
    )
    _set_start(job, span=2.0, sweep_inner=14.0, sweep_outer=14.0, reflex=2.45)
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


CIVIL_PRESETS = {
    "FPV Blended Pusher": fpv_blended_pusher,
    "Endurance Twin-Boom": endurance_twin_boom,
    "Planeur Pur": pure_glider,
}
