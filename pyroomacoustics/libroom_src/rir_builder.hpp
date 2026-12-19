#ifndef __RIR_BUILDER_HPP__
#define __RIR_BUILDER_HPP__

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

void rir_builder(py::buffer rir, const py::buffer &time, const py::buffer &alpha,
                 double fs, size_t fdl, size_t lut_gran, size_t num_threads);

void delay_sum(const py::buffer irs, const py::buffer delays, py::buffer output,
               size_t num_threads);

void directional_delay_sum(const py::buffer response,
                           const py::buffer dir_indices,
                           const py::buffer delays, const py::buffer scales,
                           py::buffer output, size_t num_threads);

py::array_t<int32_t> sample_directional_cdf(const py::buffer hist,
                                            const py::buffer bins,
                                            const py::buffer z);

void fractional_delay(py::buffer out, const py::buffer time, size_t lut_gran,
                      size_t num_threads);

void vdl_render(const py::buffer signals, const py::buffer signal_indices,
                const py::buffer delays, const py::buffer gains,
                double hop_samples, py::buffer output, size_t vdl_taps,
                size_t lut_phases, size_t num_threads);

#include "rir_builder.cpp"

#endif  // __RIR_BUILDER_HPP__
