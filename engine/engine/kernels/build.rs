fn main() {
    let _artifacts = seismic_build::Build::new("kernels")
        .source("kernels")
        .mode(seismic_build::EmitMode::Facade {
            bundle_crate: "perchcore_kernels_bundle".to_owned(),
            contracts_crate: "perchcore_kernels_contracts".to_owned(),
            cpu_crate: "perchcore_kernels_cpu".to_owned(),
        })
        .run()
        .unwrap_or_else(|error| {
            panic!("checking engine Seismic sources and generating facade bindings failed: {error}")
        });
}
