# Akshaj Raut
# Atharva Nayak

# CS 5330 Computer Vision
# Spring 2025

# Project 3   

cmake_minimum_required(VERSION 3.10)
project(OpenCVProject)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenCV and set include directories
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${Qt6Widgets_INCLUDE_DIRS})

add_executable(main main.cpp)
target_link_libraries(main ${OpenCV_LIBS})

# Find Qt6 Widgets module (or switch to Qt5 if needed)
find_package(Qt6 COMPONENTS Core Widgets REQUIRED)

# # Link with Qt6 libraries
target_link_libraries(main Qt6::Widgets)

# # Enable automatic MOC (Meta Object Compiler) for Qt signals/slots
set_target_properties(main PROPERTIES AUTOMOC ON)


