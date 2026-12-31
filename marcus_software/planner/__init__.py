"""
The planner: a description of a product in, cards on a Marcus board out.

It came from the Marcus kernel (painted-porch/marcus#992), where it ran inside
the server. Here it is a client like any other. It asks a language model what
to build, writes the designs and the first files into the project's folder, and
sends its cards as ``options.tasks``, the list any extension sends.

The modules keep the names they had in the kernel, so that the two can be read
side by side until the kernel's copy is deleted. What the planner used of the
kernel itself is small and is written anew here: ``models`` (a card),
``errors``, ``retries``, ``settings`` and ``costs``.
"""
