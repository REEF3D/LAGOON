# Session API

Every action of the window is a method of `Session`; see [Scripting](../scripting.md)
for how to use it. Changes to the scene are commands (undo, redo, the script);
view state (time, camera, camera path, 2D view) is not, unless it is taken over from another
run (`show_run`, `same_view`, `use_view`): then it goes with the items.

::: lagoonviz.core.session.Session
    options:
      inherited_members: true

## Rendering

::: lagoonviz.render.offscreen.render_session

::: lagoonviz.render.offscreen.write_png

::: lagoonviz.render.movie.frame_times

::: lagoonviz.render.movie.smooth_times

::: lagoonviz.render.movie.write_movie

::: lagoonviz.render.pathtrace.path_trace

## Figures

::: lagoonviz.render.figure.FigureSpec

::: lagoonviz.render.figure.series_figure

::: lagoonviz.render.figure.spectrum_figure

::: lagoonviz.render.figure.profile_figure

::: lagoonviz.render.figure.template_figure

::: lagoonviz.render.figure.save_figure
