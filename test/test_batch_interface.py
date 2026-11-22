"""Exercise the batch executable with GraphDefs that have eight output values."""

import subprocess
import sys
import tempfile
from pathlib import Path

import tensorflow as tf


def check(executable, directory, shape, dtype, exit_code, message):
    graph = tf.Graph()
    with graph.as_default():
        tf.compat.v1.placeholder(tf.float32, [None, 5, 12], name="input_4")
        tf.constant(list(range(8)), dtype=dtype, shape=shape, name="output_node0")
    (directory / "graph.pb").write_bytes(graph.as_graph_def().SerializeToString())
    run = subprocess.run([executable], cwd=directory, capture_output=True, text=True, timeout=120)
    if run.returncode != exit_code or message not in run.stdout:
        raise AssertionError(f"{shape}, {dtype}: exit {run.returncode}\n{run.stdout}\n{run.stderr}")


if __name__ == "__main__":
    executable = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        check(executable, directory, [2, 4], tf.float32, 0, "Output values 2: 4, 5, 6, 7")
        check(executable, directory, [4, 2], tf.float32, 6, "Expected output shape [2, 4], got [4, 2]")
        check(executable, directory, [8], tf.float32, 6, "Expected output shape [2, 4], got [8]")
        check(executable, directory, [2, 4], tf.int32, 6, "Tensor type does not match")
