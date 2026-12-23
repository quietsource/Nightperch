"""Our served binaries as instruments build them in a checkout: the engine (`perchcore-engine`),
the assessment (`perchcore-assess`), and the host-only template renderer (`perchcore-render`),
built together in one cargo invocation with `--no-default-features` so they share one feature
unification (compiling `perchcore-kernels`, `perchcore-executor`, and `perchcore-engine` once)
without enabling any development feature of `perchcore-harness`."""

from ..engine import Step

ENGINE = "{target}/release/perchcore-engine"
ASSESS = "{target}/release/perchcore-assess"
RENDER = "{target}/release/perchcore-render"
SERVED_BUILD = Step(
    "served",
    ("cargo", "build", "--release", "--no-default-features",
     "-p", "perchcore-engine-cli", "-p", "perchcore-engine", "-p", "perchcore-harness",
     "--bin", "perchcore-engine", "--bin", "perchcore-assess", "--bin", "perchcore-render"),
)
RENDER_BUILD = Step(
    "render",
    ("cargo", "build", "--release", "--no-default-features",
     "-p", "perchcore-harness", "--bin", "perchcore-render"),
)
