"""Packages: the neuralese.toml manifest, version requirements, minimal version selection, fetching from git, the
package cache and the neuralese.lock file. See docs/decisions/0005-package-manager.md and docs/reference/packages.md.
"""

from .errors import PackageError
from .project import Project, find_project

__all__ = ["PackageError", "Project", "find_project"]
