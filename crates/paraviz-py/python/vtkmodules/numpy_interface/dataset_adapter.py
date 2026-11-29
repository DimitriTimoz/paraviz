"""`vtkmodules.numpy_interface.dataset_adapter` re-exporting the paraviz shim."""

from vtk.numpy_interface.dataset_adapter import (  # noqa: F401
    CompositeDataSet,
    DataObject,
    DataSet,
    DataSetAttributes,
    VTKArray,
    WrapDataObject,
)

__all__ = [
    "VTKArray",
    "DataSetAttributes",
    "DataObject",
    "DataSet",
    "CompositeDataSet",
    "WrapDataObject",
]
