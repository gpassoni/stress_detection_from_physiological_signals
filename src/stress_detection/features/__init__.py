"""Windowed feature extraction for each WESAD signal."""

from stress_detection.features.cardiac import BVPFeaturesCreator, ECGFeaturesCreator
from stress_detection.features.eda import EDAFeaturesCreator, EDAWFeaturesCreator
from stress_detection.features.emg import EMG1FeaturesCreator, EMG2FeaturesCreator
from stress_detection.features.motion import ACCFeaturesCreator, ACCWFeaturesCreator
from stress_detection.features.respiration import RespFeaturesCreator
from stress_detection.features.temperature import (
    TempFeaturesCreator,
    TempWFeaturesCreator,
)

EXTRACTORS = {
    "ECG": ECGFeaturesCreator,
    "EDA": EDAFeaturesCreator,
    "EDAW": EDAWFeaturesCreator,
    "RESP": RespFeaturesCreator,
    "BVP": BVPFeaturesCreator,
    "TEMP": TempFeaturesCreator,
    "TEMPW": TempWFeaturesCreator,
    "EMG1": EMG1FeaturesCreator,
    "EMG2": EMG2FeaturesCreator,
    "ACC": ACCFeaturesCreator,
    "ACCW": ACCWFeaturesCreator,
}

__all__ = ["EXTRACTORS", *(cls.__name__ for cls in EXTRACTORS.values())]
