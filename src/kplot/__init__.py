from kplot.axes import *
from kplot.cmaps import *
from kplot.image import *
from kplot.plot import *
from kplot.utils import *
from kplot.movie import *

from kbasic.environment import isAnvil, anvil_user
from kbasic.parsing import File
if isAnvil and File(f'/home/{anvil_user}/.conda/envs/default/bin/ffmpeg').exists:
    from matplotlib.pyplot import rcParams
    rcParams['animation.ffmpeg_path'] = f'/home/{anvil_user}/.conda/envs/default/bin/ffmpeg'
