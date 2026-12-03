#!/usr/bin/env bash
set -euo pipefail

# list of all surface ids
surface_ids=({000..099})

for id in "${surface_ids[@]}"; do

    # facet file name
    facet_file=GaussianReturnSurfaces/"$id"_000.fct

    # --- FIRST RUN THE SIMULATION WITH TOTAL OUTPUT POWER ---
    
    # output directory path
    trace_dir="Radargrams/Cumulative/$id/traces"
    radar_dir="Radargrams/Cumulative/$id/rdrgrm"

    # make directories if they do not exist
    #mkdir -p "$trace_dir"
    #mkdir -p "$radar_dir"

    # do radar simulation
    #./radarSim \
    #    "SimInputs/Cumulative.json" \
    #    "$facet_file" \
    #    "SimInputs/target.txt" \
    #    "$trace_dir"

    # compile echoes into a single radargram
    #python ../../Utilities/compileRdrgrm.py \
    #    "$trace_dir" \
    #    "SimInputs/Cumulative.pkl" \
    #    "$radar_dir"
    
    # --- NOW RUN THE SIMULATION WITH SEPARATED OUTPUT POWER ---

    facet_file="SimInputs/surface_ensemble_$id.txt"

    # output directory path
    trace_dir="Radargrams/Separated/$id/traces"
    radar_dir="Radargrams/Separated/$id/rdrgrm"

    # make directories if they do not exist
    mkdir -p "$trace_dir"
    mkdir -p "$radar_dir"

    # do radar simulation
    ./radarSim \
        "SimInputs/Separate.json" \
        "$facet_file" \
        "SimInputs/target.txt" \
        "$trace_dir"

    # compile echoes into a single radargram
    python ../../Utilities/compileRdrgrm.py \
        "$trace_dir" \
        "SimInputs/Separate.pkl" \
        "$radar_dir"

    printf '\n====== COMPLETED %s ======\n\n' "$id"

done