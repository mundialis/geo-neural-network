#!/usr/bin/env python3
"""#############################################################################
#
# MODULE:      wrapper script for smp_inference from geo-neural-network
# AUTHOR(S):   Markus Metz, mundialis.
#
# PURPOSE:     Apply a saved model from segmentation_models.pytorch
# COPYRIGHT:   (C) 2025 by mundialis GmbH & Co. KG
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
############################################################################
"""

# after a model from segmentation_models.pytorch has been trained (and finetuned) # noqa: E501
# use this locally saved model for inference

# adapted from
# https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/examples/upernet_inference_pretrained.ipynb # noqa: E501

import argparse
import configparser
import pathlib

from geo_neural_network.smp_lib.smp_inference import smp_infer


def main(config):
    """Pass arguments from config file to smp_infer."""
    data_dir = config["data_dir"]

    num_classes = config["num_classes"]

    # path to folder with saved smp model
    model_path = config["model_path"]

    output_path = config["output_path"]
    if not pathlib.Path(output_path).is_dir():
        pathlib.Path(output_path).mkdir(parents=True)

    # optional class probabilities
    kwargs = {}
    output_path_prob = config["output_path_prob"]
    if output_path_prob:
        if not pathlib.Path(output_path_prob).is_dir():
            pathlib.Path(output_path_prob).mkdir(parents=True)
        kwargs["output_path_prob"] = output_path_prob

    smp_infer(
        data_dir=data_dir,
        input_model_path=model_path,
        num_classes=num_classes,
        output_path=output_path,
        **kwargs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a model from segmentation_models.pytorch",
    )
    parser.add_argument("configfile", help="Path to configfile.")

    args = parser.parse_args()

    confparser = configparser.ConfigParser()
    confparser.read(args.configfile)

    config = {}
    config["data_dir"] = confparser.get("dataset", "data_dir")
    config["num_classes"] = int(confparser.get("dataset", "num_classes"))
    config["model_path"] = confparser.get("model", "model_path")
    config["output_path"] = confparser.get("output", "output_path")
    config["output_path_prob"] = confparser.get(
        "output",
        "output_path_prob",
        fallback=None,
    )
    config["prob_drop_bg"] = confparser.getboolean(
        "output",
        "prob_drop_bg",
        fallback=False,
    )

    main(config)
