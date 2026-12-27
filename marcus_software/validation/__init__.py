"""
The review of a builder's code: its small parts.

A builder closes an ``implement`` card, and before the card counts as done
its tests are run and a model is asked whether the code does what the card
asks for. The kernel does that today, in ``src/ai/validation/``, and it is
moving here a few files at a time (painted-porch/marcus#929):

- ``work_analyzer``: the reviewer. It runs the tests that go with a card's
  files and asks a model about the rest;
- ``claude_code``: the model it asks, through Claude Code;
- ``validation_models``: what the review looks at and what it finds;
- ``task_filter``: which cards are reviewed;
- ``retry_tracker``: whether a builder came back with the same faults.

They come from the kernel's files at ``5bedbaf3`` (painted-porch/marcus#973 and
#974); ``claude_code`` is new. The kernel's tracker also sends a usage event for
each repeated review, and an extension has no such channel.

The verifier uses them through :mod:`marcus_software.review`, when it is started
with ``--review`` (painted-porch/marcus#975). Until the kernel stops reviewing
(painted-porch/marcus#976), a change to one copy belongs in the other too.
"""
