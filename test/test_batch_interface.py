"""Exercise the batch executable with GraphDefs that have eight output values."""

import subprocess
import sys
import tempfile
from pathlib import Path

import tensorflow as tf


def check(executable, directory, shape, dtype, exit_code, message, input_dtype=tf.float32):
    graph = tf.Graph()
    with graph.as_default():
        tf.compat.v1.placeholder(input_dtype, [None, 5, 12], name="input_4")
        tf.constant(list(range(8)), dtype=dtype, shape=shape, name="output_node0")
    (directory / "graph.pb").write_bytes(graph.as_graph_def().SerializeToString())
    run = subprocess.run([executable], cwd=directory, capture_output=True, text=True, timeout=120)
    if run.returncode != exit_code or message not in run.stdout:
        raise AssertionError(
            f"output {shape} {dtype.name}, input {input_dtype.name}: "
            f"expected exit {exit_code} with {message!r} on stdout, got exit {run.returncode}\n"
            f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
        )


if __name__ == "__main__":
    executable = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        check(executable, directory, [2, 4], tf.float32, 0, "Output values 2: 4, 5, 6, 7")
        check(executable, directory, [4, 2], tf.float32, 7, "Expected output shape [2, 4], got [4, 2]")
        check(executable, directory, [8], tf.float32, 7, "Expected output shape [2, 4], got [8]")
        check(executable, directory, [2, 4], tf.int32, 8, "Tensor type does not match")
        # A float feed into an int32 placeholder fails inside SessionRun.
        check(executable, directory, [2, 4], tf.float32, 6, "Failed to run session", input_dtype=tf.int32)
