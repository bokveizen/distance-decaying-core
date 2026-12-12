"""Compare batched bounded BFS with independent full recomputation."""
from pathlib import Path
import math
import subprocess
import tempfile

with tempfile.TemporaryDirectory() as directory:
    graph = Path(directory) / "graph"
    output = graph.with_suffix(".out")
    for edges in ["1 1\n", "0 1\n1 2\n2 0\n2 3\n4 5\n6 6\n",
                  "".join(f"{i} {i+1}\n" for i in range(24))]:
        graph.write_text(edges)
        for family, rate in [("poly", "1"), ("poly", "10"), ("exp", "2")]:
            for h in ("0", "1", "2", "3", "40"):
                def run(binary):
                    subprocess.run(["build/"+binary, graph, output, family, rate, h],
                                   check=True, stdout=subprocess.DEVNULL)
                    return {n: float(score) for n, score in
                            (line.split() for line in output.read_text().splitlines())}
                ref, actual = run("truncation_reference"), run("truncated")
                assert ref and ref.keys() == actual.keys()
                for n in ref:
                    assert math.isclose(ref[n], actual[n], abs_tol=1e-10), (family, rate, h, n)
print("45 truncation comparisons passed")
