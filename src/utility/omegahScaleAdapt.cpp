//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

// Reads an Omega_h mesh, scales its mesh size field so that the element count
// grows by a requested factor (100 by default), adapts the mesh to the scaled
// size field, and writes the result. The nodal fields Albany reads from or
// writes to the mesh are carried over to the new mesh by linear interpolation.
//
// The size field is the vertex 'metric' tag, which Albany's Omega_h adaptation
// leaves on the meshes it writes. If the mesh has no 'metric' tag, or with
// --implied, the size field implied by the current edge lengths is used.

#include <Omega_h_adapt.hpp>
#include <Omega_h_array_ops.hpp>
#include <Omega_h_cmdline.hpp>
#include <Omega_h_file.hpp>
#include <Omega_h_library.hpp>
#include <Omega_h_mesh.hpp>
#include <Omega_h_metric.hpp>

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  auto lib = Omega_h::Library(&argc, &argv);
  auto world = lib.world();
  const bool isRoot = (world->rank() == 0);

  Omega_h::CmdLine cmdline;
  cmdline.add_arg<std::string>("input.osh");
  cmdline.add_arg<std::string>("output.osh");
  auto& factorFlag = cmdline.add_flag("--factor",
      "factor by which to increase the element count (default 100)");
  factorFlag.add_arg<double>("factor");
  cmdline.add_flag("--implied",
      "scale the size field implied by the current edge lengths instead of the 'metric' tag");
  auto& vtkFlag = cmdline.add_flag("--vtk", "also write the adapted mesh in VTK format");
  vtkFlag.add_arg<std::string>("output.vtk");
  if (!cmdline.parse_final(world, &argc, argv)) return -1;

  const auto pathIn = cmdline.get<std::string>("input.osh");
  const auto pathOut = cmdline.get<std::string>("output.osh");
  double factor = 100.0;
  if (cmdline.parsed("--factor")) factor = cmdline.get<double>("--factor", "factor");
  if (factor <= 0.0) {
    if (isRoot) std::cerr << "error: --factor must be positive\n";
    return -1;
  }

  // the mesh may have fewer parts than there are ranks; the extra ranks start empty
  Omega_h::Mesh mesh(&lib);
  Omega_h::binary::read(pathIn, world, &mesh, /*strict=*/false);
  // vertex size fields need the full element cavity around each vertex
  mesh.set_parting(OMEGA_H_GHOSTED);

  const auto dim = mesh.dim();
  const auto nelemsBefore = mesh.nglobal_ents(dim);

  Omega_h::Reals metric;
  if (!cmdline.parsed("--implied") && mesh.has_tag(Omega_h::VERT, "metric")) {
    if (isRoot) std::cout << "scaling the mesh 'metric' tag\n";
    metric = mesh.get_array<Omega_h::Real>(Omega_h::VERT, "metric");
  } else {
    if (isRoot) std::cout << "scaling the size field implied by the current edge lengths\n";
    metric = Omega_h::get_implied_isos(&mesh);
  }
  const auto metricNcomps = Omega_h::divide_no_remainder(metric.size(), mesh.nverts());

  // Scale the size field so that the mesh it describes has factor times as many
  // elements as the current mesh. The element count implied by a size field
  // is not the current count unless the mesh already conforms to it, so the
  // scalar is computed from the target count rather than from the factor alone.
  const double targetNelems = factor * static_cast<double>(nelemsBefore);
  const auto expectedNelems = Omega_h::get_expected_nelems(&mesh, metric);
  const auto scalar = Omega_h::get_metric_scalar_for_nelems(&mesh, metric, targetNelems);
  const auto targetMetric = Omega_h::multiply_each_by(metric, scalar);

  // 'metric' is the size field of the current mesh and 'target_metric' the scaled
  // one; the loop below moves 'metric' towards 'target_metric' in steps
  mesh.remove_tag(Omega_h::VERT, "metric");
  mesh.add_tag(Omega_h::VERT, "metric", metricNcomps, metric);
  mesh.add_tag(Omega_h::VERT, "target_metric", metricNcomps, targetMetric);
  if (isRoot) {
    std::cout << "elements: current " << nelemsBefore
              << ", implied by the size field " << expectedNelems
              << ", target " << targetNelems << "\n"
              << "metric scaled by " << scalar << " (edge lengths by "
              << 1.0 / std::sqrt(scalar) << ")\n";
  }

  // Omega_h drops every tag that is not listed in xfer_opts, except for the
  // coordinates, the metrics, and the geometric classification.
  const std::vector<std::string> vertexTags = {
    "ice_thickness", "surface_height", "temperature", "basal_friction",
    "bed_topography", "velocity", "thickness_forcing",
    "observed_surface_velocity", "observed_surface_velocity_RMS",
    "solution", "solution_dot"};
  Omega_h::AdaptOpts opts(&mesh);
  opts.verbosity = Omega_h::EACH_ADAPT;
  for (const auto& name : vertexTags) {
    if (!mesh.has_tag(Omega_h::VERT, name)) {
      if (isRoot) std::cout << "warning: the mesh has no vertex tag '" << name << "', skipping it\n";
      continue;
    }
    if (mesh.get_tagbase(Omega_h::VERT, name)->type() != OMEGA_H_F64) {
      if (isRoot) std::cout << "warning: vertex tag '" << name
                            << "' is not real valued and can not be interpolated, skipping it\n";
      continue;
    }
    opts.xfer_opts.type_map[name] = OMEGA_H_LINEAR_INTERP;
  }

  // Adapting to the scaled size field in one step leaves some of the original
  // edges unsplit, because every split of them would create an element below
  // the minimum allowed quality. Approaching it in steps, as Omega_h's
  // grade_fix_adapt does, avoids that.
  while (Omega_h::approach_metric(&mesh, opts)) {
    Omega_h::adapt(&mesh, opts);
  }

  const auto nelemsAfter = mesh.nglobal_ents(dim);
  if (isRoot) {
    std::cout << "elements: before " << nelemsBefore << ", after " << nelemsAfter
              << ", ratio " << static_cast<double>(nelemsAfter) / nelemsBefore << "\n";
  }

  Omega_h::binary::write(pathOut, &mesh);
  if (cmdline.parsed("--vtk")) {
    Omega_h::vtk::write_parallel(cmdline.get<std::string>("--vtk", "output.vtk"), &mesh, dim);
  }
  return 0;
}
