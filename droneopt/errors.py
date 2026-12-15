"""Domain errors shared by computation and presentation layers."""


class DroneOptPhysicsError(ValueError):
    """The requested flight point is outside the physical model domain."""


class MeshGenerationError(RuntimeError):
    """Geometry construction or mesh verification failed."""


class SolverNotFoundError(FileNotFoundError):
    """A requested external solver is unavailable."""
