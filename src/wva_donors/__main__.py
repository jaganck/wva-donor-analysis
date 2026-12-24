"""Allow ``python -m wva_donors`` as a shortcut for ``wva-pipeline``."""

from wva_donors.pipeline import main

raise SystemExit(main())
