//! Checked, generated bindings for the development-only machine line probe
//! kernels (`line/`), separated from `perchcore-kernels` so served engines and
//! `perchcore-harness` share one `perchcore-kernels` build.

#![allow(non_snake_case)]

include!(concat!(env!("OUT_DIR"), "/line.rs"));
