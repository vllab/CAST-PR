from src.utils.localization import read_pose_file


class CachedPoses:
    """Initial poses precomputed by another localiser (ACE, GLACE, DFNet, Marepo, ACE-G)."""

    def __init__(self, path: str):
        self.path = path
        self.poses = read_pose_file(path)

    def __call__(self, query: dict) -> dict:
        name = query["name"]
        for candidate in (name, name.replace("/", "_"), name.replace("/", "-")):
            if candidate in self.poses:
                return {"pose_w2c": self.poses[candidate].copy(), "inliers": 0}
        raise KeyError(f"No cached pose for {name} in {self.path}.")
