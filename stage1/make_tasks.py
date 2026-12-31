"""Print the task list for run_stage1.sbatch: every model, age set and held-out cluster.

Independent ages changed the six-cluster fits very little, so clusters are held out only without them.
"""

from prepare_clusters import CLUSTERS

HOLDS = ["full"] + [n.replace(" ", "") for n in CLUSTERS]


def main():
    """Print one task per line."""
    for base in ("parsec", "mist"):
        print(base, "none free full")                         # no shared terms, so nothing to hold out
        print(base, "none free full --raw-parallax")
        for version in ("A", "B"):
            for ages in ("free", "all"):
                for hold in HOLDS if ages == "free" else HOLDS[:1]:
                    print(base, version, ages, hold)
            print(base, version, "free full --raw-parallax")


if __name__ == "__main__":
    main()
