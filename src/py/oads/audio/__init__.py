"""Audio datasets: clip archives decoded to PCM waveform matrices and MIDI
performances decoded to (pitch, step, duration) event matrices.

Waveform loaders upload a [N, 1, S] f32 sample matrix and a [N] f32 label
matrix; sequence loaders expose fixed-length event windows as device
slices. Both collate through `oa.data` without padding.
"""

from .crema_d import CremaD
from .earnings21 import Earnings21
from .earnings22 import Earnings22
from .esc50 import Esc50
from .fleurs import Fleurs
from .groove import Groove
from .gtzan import Gtzan
from .librispeech import Librispeech
from .librispeech_eval import LibrispeechEval
from .librispeech_train import LibrispeechTrain
from .libritts import Libritts
from .libritts_r import LibrittsR
from .ljspeech import LjSpeech
from .maestro import Maestro
from .mini_speech_commands import MiniSpeechCommands
from .musan import Musan
from .nsynth import Nsynth
from .ravdess_speech import RavdessSpeech
from .rirs_noises import RirsNoises
from .speech_commands import SpeechCommands
from .spoken_digit import SpokenDigit
from .vctk import Vctk
from .voicebank_demand import VoicebankDemand
from .waves_yesno import WavesYesno

__all__ = ["CremaD", "Earnings21", "Earnings22", "Esc50", "Fleurs", "Groove", "Gtzan", "Librispeech", "LibrispeechEval", "LibrispeechTrain", "Libritts", "LibrittsR", "LjSpeech", "Maestro", "MiniSpeechCommands", "Musan", "Nsynth", "RavdessSpeech", "RirsNoises", "SpeechCommands", "SpokenDigit", "Vctk", "VoicebankDemand", "WavesYesno"]
