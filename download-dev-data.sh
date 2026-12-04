#!/bin/bash

# Download the data
mkdir dev-data
echo "Downloading data ..."
wget --no-verbose https://huggingface.co/datasets/roitberg-group/torchani-tests-pickled-files/resolve/main/download.zip
echo "Extracting data ..."
unzip -q download.zip -d dev-data/hf-data || [[ $? == 2 ]]  # unzip return 2 for dropbox created zip file
rm download.zip

# sdists and some source archives drop the test data symlinks, so recreate them
for d in ANI1_subset NIST NeuroChemOptimized benzene-md tripeptide-md; do
    [ -L "tests/resources/$d" ] || ln -s "../../dev-data/hf-data/test_data/$d" "tests/resources/$d"
done
