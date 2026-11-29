"""Minimal `vtk.numpy_interface.dataset_adapter` shim backed by `paraview._dataset`.

Provides the VTK 9 `dataset_adapter` surface commonly used in ParaView Python
scripts after `Fetch()`:

    import vtk.numpy_interface.dataset_adapter as dsa
    w = dsa.WrapDataObject(Fetch(proxy))
    arr = w.PointData["RTData"]   # VTKArray (numpy.ndarray subclass)
    pts = w.Points                # VTKArray (N x 3)
"""

import numpy as _np

from paraview._dataset import DataArrayView as _DataArrayView
from paraview._dataset import DataObject as _RawDataObject
from paraview._dataset import FieldDataView as _FieldDataView
from paraview._dataset import vtk_to_numpy as _vtk_to_numpy


class VTKArray(_np.ndarray):
    """NumPy ndarray subclass carrying `.VTKObject` and `.DataSet` metadata."""

    def __new__(cls, input_array, dataset=None, vtkobject=None):
        arr = _np.asarray(input_array).view(cls)
        arr.DataSet = dataset
        arr.VTKObject = vtkobject
        return arr

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.DataSet = getattr(obj, "DataSet", None)
        self.VTKObject = getattr(obj, "VTKObject", None)


class DataSetAttributes:
    """Wrapper around `FieldDataView` returning `VTKArray` instances."""

    def __init__(self, field_view, dataset=None):
        self._field = field_view
        self._dataset = dataset

    def keys(self):
        return list(self._field.keys())

    def values(self):
        return [self._field[k] for k in self._field.keys()]

    def items(self):
        return [(k, self[k]) for k in self._field.keys()]

    def __getitem__(self, name):
        raw = self._field[name]
        return VTKArray(_vtk_to_numpy(raw), dataset=self._dataset, vtkobject=raw)

    def GetArray(self, name_or_index):
        raw = self._field.GetArray(name_or_index)
        return VTKArray(_vtk_to_numpy(raw), dataset=self._dataset, vtkobject=raw)

    def GetArrayName(self, i):
        return self._field.GetArrayName(i)

    def GetNumberOfArrays(self):
        return self._field.GetNumberOfArrays()

    def __iter__(self):
        for k in self._field.keys():
            yield self[k]

    def __contains__(self, name):
        return name in self._field.keys()

    def __repr__(self):
        return f"<DataSetAttributes arrays={sorted(self._field.keys())}>"


class DataObject:
    """VTK `dataset_adapter.DataObject` wrapper around `paraview._dataset.DataObject`."""

    def __init__(self, vtkobject):
        self.VTKObject = vtkobject

    def HasAttributes(self, attr_type):
        return attr_type in (0, 1)

    def GetAttributes(self, attr_type):
        if attr_type == 0:
            return self.GetPointData()
        if attr_type == 1:
            return self.GetCellData()
        raise ValueError(f"unsupported attribute association: {attr_type!r}")

    def GetPointData(self):
        return DataSetAttributes(self.VTKObject.PointData, dataset=self.VTKObject)

    def GetCellData(self):
        return DataSetAttributes(self.VTKObject.CellData, dataset=self.VTKObject)

    @property
    def PointData(self):
        return self.GetPointData()

    @property
    def CellData(self):
        return self.GetCellData()

    def __repr__(self):
        return f"<dsa.{type(self).__name__} {self.VTKObject!r}>"


class DataSet(DataObject):
    """VTK `dataset_adapter.DataSet` wrapper exposing `.Points` as a `VTKArray`."""

    def GetPoints(self):
        pts_view = self.VTKObject.GetPoints()
        raw = pts_view.GetData()
        return VTKArray(_vtk_to_numpy(raw), dataset=self.VTKObject, vtkobject=pts_view)

    @property
    def Points(self):
        return self.GetPoints()

    def GetNumberOfPoints(self):
        return self.VTKObject.GetNumberOfPoints()

    def GetNumberOfCells(self):
        return self.VTKObject.GetNumberOfCells()

    def GetBounds(self):
        return self.VTKObject.GetBounds()


class CompositeDataSet(DataObject):
    """VTK `dataset_adapter.CompositeDataSet` wrapper for multi-block datasets."""

    def GetNumberOfBlocks(self):
        return self.VTKObject.GetNumberOfBlocks()

    def GetBlock(self, i):
        return WrapDataObject(self.VTKObject.GetBlock(i))

    def __iter__(self):
        for i in range(self.GetNumberOfBlocks()):
            yield self.GetBlock(i)


def WrapDataObject(ds):
    """Wrap a `Fetch()` dataset object into a `dataset_adapter.DataSet` / `CompositeDataSet`."""
    if isinstance(ds, DataObject):
        return ds
    if not isinstance(ds, _RawDataObject):
        raise TypeError(
            f"WrapDataObject() expected a fetched dataset DataObject, got {type(ds).__name__}"
        )
    if ds.GetNumberOfBlocks() > 0 or ds.meta.get("type") == "MultiBlock":
        return CompositeDataSet(ds)
    return DataSet(ds)


__all__ = [
    "VTKArray",
    "DataSetAttributes",
    "DataObject",
    "DataSet",
    "CompositeDataSet",
    "WrapDataObject",
]
