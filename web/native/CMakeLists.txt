# ggml as a subproject: its standalone build needs files that llama.cpp source trees may lack
cmake_minimum_required(VERSION 3.14)
project(audio-ggml C CXX)
add_subdirectory(${GGML} ggml)
