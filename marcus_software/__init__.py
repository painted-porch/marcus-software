"""
The software-building extension for Marcus.

Marcus is a coordinator in which independent AI agents pull tasks from a
shared board. Its kernel holds the board and the rules for taking and
finishing work, and knows nothing about what the work is. This package is
where the knowledge of one kind of work, building software, is being moved:
turning a description into a board of tasks, the worker's software duties,
and the checks that say the software works.

Everything it takes from Marcus comes through ``marcus_software.kernel``: the
marcus-toolkit MCP client, and no kernel code.
"""
