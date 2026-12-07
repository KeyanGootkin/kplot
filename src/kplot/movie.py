# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                             Imports                             <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
from kplot.cmaps import auto_norm
from kplot.image import show
from kbasic.strings import purple
from kbasic.bar import verbose_bar
from kbasic.parsing import ensure_path
from kbasic.environment import isAnvil
from os import system
from os.path import abspath
from glob import glob
from typing import Callable
from functools import wraps
from numpy import ndarray, array
from matplotlib.pyplot import subplots, rcParams
from matplotlib.figure import Figure

# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                            Functions                            <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
def ffmpeg(
        file_name: str,
        source: str = "./frames", destination: str = "./",
        fps: int = 30, verbose: bool = False,
        log=8, vcodec='libx264', pix_fmt='yuv420p',
        ffmpeg_path = None
    ) -> None:
    """
    take a folder of images and use ffmpeg to turn those into a video

    Args:
        file_name (str): name of the video file, probably will only work with .mp4, if no extension uses mp4.
        source (str, optional): the folder filled with images. Defaults to "./frames".
        destination (str, optional): where to put the video. Defaults to "./".
        fps (int, optional): frames per second of video. Defaults to 30.
        verbose (bool, optional): passed to ffmpeg. Defaults to False.
        log (int, optional): passed to ffmpeg. Defaults to 8.
        vcodec (str, optional): passed to ffmpeg. Defaults to 'libx264'.
        pix_fmt (str, optional): pass to ffmpeg. Defaults to 'yuv420p'.
        ffmpeg_path (_type_, optional): pass to ffmpeg. Defaults to None.

    Raises:
        EnvironmentError: stop if the ffmpeg_path or rcParams['animation.ffmpeg_path'] doesn't work.
    """
    file_path: str = abspath(destination) + '/' + file_name
    if not file_path.endswith('.mp4'): file_path += ".mp4"
    if verbose: print(purple("FFMPeg running..."))
    cmd = rcParams["animation.ffmpeg_path"] if not ffmpeg_path else ffmpeg_path
    exit_status = system(
        f"{cmd} -loglevel {log} -framerate {fps} -pattern_type glob -i '{source+'/*.png'}' -c:v {vcodec} -pix_fmt {pix_fmt} -y {file_path}"
    )
    if exit_status != 0: raise EnvironmentError(f"{cmd} probably doesn't exist, ")

def func_video(
        video_name: str, fig: Figure, updater: Callable, N: int,
        frames: str = f"./.temp", destination: str = "./",
        dpi: int = 100, fps: int = 30, verbose=True,
        vcodec='libx264', pix_fmt='yuv420p',
        leave_frames=False,
        **updater_kwargs
    ) -> None:
    ensure_path(f"{frames}/{video_name}")
    if len(glob(f"{frames}/*.png"))>0: system(f"rm {frames}/*.png")
    ndigits = len(str(N))
    # if the size isn't divisible by 2 ffmpeg gets mad???
    [wpix, hpix] = (array(fig.get_size_inches()) * dpi // 1).astype(int)
    if wpix%2==1: wpix += 1
    if hpix%2==1: hpix += 1
    fig.set_size_inches(wpix/dpi, hpix/dpi)
    # make the frames and save them to the frames directory
    for i in verbose_bar(range(N), verbose):
        updater(i, **updater_kwargs)
        fig.savefig(f"{frames}/{video_name}/{str(i).zfill(ndigits)}.png", dpi=dpi)
    # make the video
    ffmpeg(
        video_name, 
        source=f"{frames}/{video_name}/", destination=destination, 
        fps=fps, vcodec=vcodec, pix_fmt=pix_fmt
    )
    if not leave_frames: system(f'rm -r {frames}')

def line_video(
    xs, ys,
    fname,
    destination: str = '.',
    ax=None, figsize=(5, 5),
    fps=20, dpi=100,
    **kwargs
):
    if not ax: fig, ax = subplots(figsize=figsize)
    fig = ax.get_figure()
    [line] = ax.plot(xs[0], ys[0], **kwargs)
    def update(f: int):
        line.set_data(xs[f], ys[f])
    func_video(fname, fig, update, len(xs), fps=fps, dpi=dpi, destination=destination)

def lines_video(
        data,
        fname,
        destination: str = '.', frames='./frames',
        ax=None, figsize=(5,5),
        fps=20, dpi=100
) -> None:
    if not ax: fig, ax = subplots(figsize=figsize)
    fig = ax.get_figure()
    lines = []
    for (x, y) in data:
        line, = ax.plot(x[0], y[0])
        lines.append(line)
    def update(i: int) -> None:
        for (x, y), line in zip(data, lines):
            line.set_data(x[i], y[i])
    func_video(fname, fig, update, min([len(data[i][0]) for i in range(len(data))]), fps=fps, dpi=dpi, destination=destination, frames=frames)

def show_video(
    frames: ndarray,
    fname: str,
    ax = None,
    norm = 'linear',
    destination: str = '.',
    fps: int = 30,
    dpi=100,
    **kwargs
):
    # create figure and axis 
    if isinstance(norm, str): norm = auto_norm(norm, frames)
    fig,ax,img = show(frames[0], ax=ax, norm=norm, show=False, **kwargs)
    def update(f: int):
        img.set_array(frames[f])
    func_video(fname, fig, update, len(frames), destination=destination, fps=fps, dpi=dpi)

# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
# >-|===|>                            Decorators                           <|===|-<
# !==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==!==
def line_video_function(func: Callable):
    @wraps(func)
    def line_video_wrapper(*args, ax=None, save="default.gif", **kwargs):
        # Calculate data via func
        xs, ys = func(*args, **kwargs)
        line_video(xs, ys, save, ax=ax)
    return line_video_wrapper

def show_video_function(func: Callable):
    @wraps(func)
    def simple_video_wrapper(*args, save="default.gif", norm='linear', **kwargs):
        frames = func(*args, **kwargs)
        show_video(frames, save, norm=norm)
    return simple_video_wrapper