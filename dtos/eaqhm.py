from typing import Literal, Tuple, Union
from pydantic import BaseModel, ConfigDict, Field, field_validator

class eaQHMAnalysisAndSynthesisInput(BaseModel):
    """
    The analysis parameters of eaQHMAnalysisAndSynthesisFromSignal that a client can set.
    Every field is optional and defaults to the function's default.
    """
    model_config = ConfigDict(extra="forbid")

    # speechFile: str # TODO make it file
    gender: Union[Literal["male", "female", "child", "other"], Tuple[float, float]] = Field(
        "other", title="Gender",
        description="Sets the pitch search range: male 70–180 Hz, female 160–300 Hz, child 300–600 Hz, "
                    "other 70–500 Hz, or a [min, max] pair in Hz.")
    step: int = Field(15, ge=1, title="Step", description="The step size of the processing in samples.")
    maxAdpt: int = Field(10, ge=0, le=20, title="Maximum adaptations",
                         description="The maximum number of adaptations after the first analysis.")
    pitchPeriods: int = Field(3, ge=1, title="Pitch periods",
                              description="The analysis window size, in pitch periods.")
    analysisWindow: int = Field(32, ge=1, title="Analysis window",
                                description="The steps of the pitch analysis window, where the analysis starts.")
    fullWaveform: bool = Field(True, title="Full waveform",
                               description="Analyse the full waveform, instead of only its voiced parts.")
    fc: int = Field(0, ge=0, title="High-pass cutoff",
                    description="Applies a high-pass filter at this frequency in Hz first. 0 applies none.")
    partials: int = Field(0, ge=0, title="Partials",
                          description="The number of partials. 0 derives it from the pitch estimates.")

    @field_validator("gender")
    @classmethod
    def check_pitch_range(cls, gender):
        if isinstance(gender, tuple) and not 0 < gender[0] < gender[1]:
            raise ValueError("a pitch range must be [min, max] with 0 < min < max")
        return gender
