"""The tabs, in the order the guide takes the steps."""

from tomo_pal.gui.tabs.align import AlignTab
from tomo_pal.gui.tabs.batch import BatchTab
from tomo_pal.gui.tabs.chemistry import ChemistryTab
from tomo_pal.gui.tabs.data import DataTab
from tomo_pal.gui.tabs.energy import EnergyTab
from tomo_pal.gui.tabs.export import ExportTab
from tomo_pal.gui.tabs.preview import PreviewTab
from tomo_pal.gui.tabs.raw import RawTab
from tomo_pal.gui.tabs.volume import VolumeTab

TABS = (DataTab, RawTab, AlignTab, EnergyTab, PreviewTab, BatchTab, VolumeTab, ChemistryTab, ExportTab)
