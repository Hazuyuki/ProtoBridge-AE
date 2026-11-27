build_lib_example(
  NAME gpu-cluster-example
  SOURCE_FILES gpu-cluster-example.cc
  LIBRARIES_TO_LINK ${libgpu-cluster}
                  ${libpoint-to-point}
                  ${libnetwork}
                  ${libcore}
)

build_lib_example(
  NAME workload-example
  SOURCE_FILES workload-example.cc
  LIBRARIES_TO_LINK ${libgpu-cluster}
                  ${libpoint-to-point}
                  ${libnetwork}
                  ${libcore}
)

build_lib_example(
  NAME calibration-example
  SOURCE_FILES calibration-example.cc
  LIBRARIES_TO_LINK ${libgpu-cluster}
                  ${libpoint-to-point}
                  ${libnetwork}
                  ${libcore}
)

build_lib_example(
  NAME bandwidth-test
  SOURCE_FILES bandwidth-test.cc
  LIBRARIES_TO_LINK ${libgpu-cluster}
                  ${libpoint-to-point}
                  ${libnetwork}
                  ${libcore}
)

build_lib_example(
  NAME validation-example
  SOURCE_FILES validation-example.cc
  LIBRARIES_TO_LINK ${libgpu-cluster}
                  ${libpoint-to-point}
                  ${libnetwork}
                  ${libcore}
)

build_lib_example(
  NAME heterogeneous-topology-example
  SOURCE_FILES heterogeneous-topology-example.cc
  LIBRARIES_TO_LINK ${libgpu-cluster}
                  ${libpoint-to-point}
                  ${libnetwork}
                  ${libcore}
)

build_lib_example(
  NAME ring-topology-example
  SOURCE_FILES ring-topology-example.cc
  LIBRARIES_TO_LINK ${libgpu-cluster}
                  ${libpoint-to-point}
                  ${libnetwork}
                  ${libcore}
)

build_lib_example(
  NAME hybrid-cluster-example
  SOURCE_FILES hybrid-cluster-example.cc
  LIBRARIES_TO_LINK ${libgpu-cluster}
                  ${libpoint-to-point}
                  ${libnetwork}
                  ${libcore}
)
