"""Scientific contract checks: ignore labels at inference, units, geometry and area."""
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from waterdetect.core import (features_from_arrays, confusion, metrics, select_threshold,
                              load_inputs, write_outputs, pixel_area_grid)


def test_feature_units_and_band_algebra():
    s1=np.array([[[-10.]],[[-20.]]],np.float32)
    s2=np.array([1000,2000,1000,4000,1000,500],np.float32).reshape(6,1,1)
    f=features_from_arrays(s1,s2)[0,0]
    assert len(f)==13
    np.testing.assert_allclose(f[:3],[-10,-20,10])
    np.testing.assert_allclose(f[3:9],[.1,.2,.1,.4,.1,.05])
    np.testing.assert_allclose(f[9:],[-1/3,1/3,.6,.6],rtol=1e-6)


def test_confusion_and_metrics():
    c=confusion(np.array([0,0,1,1]),np.array([0,1,0,1]))
    np.testing.assert_array_equal(c,[1,1,1,1])
    m=metrics(c)
    assert m['f1']==.5 and m['iou']==1/3 and m['false_positive_rate']==.5
    with pytest.raises(ValueError):confusion([-1,0],[0,1])
    assert metrics([4,0,0,0])['f1'] is None


def test_threshold_uses_weights_and_direction():
    threshold,_=select_threshold(np.array([.1,.3,.7,.9]),np.array([0,0,1,1]),np.ones(4),[.2,.5,.8])
    assert threshold==.5
    threshold,_=select_threshold(np.array([-30,-25,-10,-5]),np.array([1,1,0,0]),np.ones(4),[-27,-20,-7],direction='less')
    assert threshold==-20
    scores=np.array([.2,.4,.6]);labels=np.array([1,0,1])
    plain,_=select_threshold(scores,labels,np.ones(3),[.1,.5])
    weighted,_=select_threshold(scores,labels,np.array([1,10,1]),[.1,.5])
    assert plain==.1 and weighted==.5


def test_geodesic_area_not_constant_100m2():
    p=dict(crs=rasterio.crs.CRS.from_epsg(4326),height=4,width=4,
           transform=from_origin(93,27,.0000898315,.0000898315))
    area=pixel_area_grid(p)
    assert area.shape==(4,4)
    assert 85<float(area.mean())<95  # longitude-degree pixels narrow at 27 N


def test_inference_needs_no_reference_and_preserves_nodata(tmp_path):
    p=dict(driver='GTiff',width=4,height=4,crs='EPSG:4326',transform=from_origin(93,27,.0001,.0001))
    s1=np.full((2,4,4),-15,np.float32);s1[:,0,0]=np.nan
    s2=np.broadcast_to(np.arange(1,14,dtype=np.uint16)[:,None,None]*1000,(13,4,4)).copy()
    with rasterio.open(tmp_path/'s1.tif','w',count=2,dtype='float32',nodata=np.nan,**p) as d:d.write(s1)
    with rasterio.open(tmp_path/'s2.tif','w',count=13,dtype='uint16',nodata=0,**p) as d:d.write(s2)
    f,v,profile,_=load_inputs(tmp_path/'s1.tif',tmp_path/'s2.tif')
    assert f.shape==(4,4,13) and not v[0,0] and v.sum()==15
    # A 13-band stack includes B8A; SWIR B11/B12 must read bands 12/13.
    np.testing.assert_allclose(f[1,1,3:9],[.2,.3,.4,.8,1.2,1.3])
    write_outputs(tmp_path/'prediction',np.full((4,4),.8),v,profile,.5)
    with rasterio.open(tmp_path/'prediction_water.tif') as d:
        a=d.read(1);assert a[0,0]==255 and np.all(a[v]==1)
        assert d.crs==profile['crs'] and d.transform==profile['transform']


def test_event_partition_is_disjoint_and_core_is_untouched():
    path=Path('results/manifest.json')
    if not path.exists():pytest.skip('Run audit first')
    rows=json.loads(path.read_text())
    groups={s:{r['event'] for r in rows if r['split']==s} for s in ['train','validation','test']}
    assert not groups['train'] & groups['validation']
    assert not groups['train'] & groups['test']
    assert not groups['validation'] & groups['test']
    assert groups['test']=={'India'}
    assert all(r['split']=='test' for r in rows if r['core_study'])
    assert len({r['chip_id'] for r in rows})==len(rows)
