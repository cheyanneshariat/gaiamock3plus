"""Native bright DR4 PSF with measured AC-centre and width changes."""
from pathlib import Path

import numpy as np
from scipy import sparse

from .dr4_psf import BrightWindowPSF, AL_PITCH, AC_PITCH
from .dr4_line_response import interpolate, phase_normalize

# Rowell et al. 2026, Table 1, seconds after masking dead TDI lines.
TEXP = np.zeros(16)
TEXP[[0,4,7,8,9,10,11,12]] = [4.41670,.01572,.12580,.25160,.50319,1.00639,2.01277,2.85012]

def design(context, gate_centres, model):
    gate = np.asarray(context["gate"], int)
    n = len(gate)
    row, ccd, fov = [np.asarray(context[k], int) for k in ("row","ccd","fov")]
    unit = ((row-1)*8+ccd-2)*2+fov-1
    color = np.clip((np.asarray(context["nu"])-1.45)/.2, -2, 2)
    mag = np.clip(np.asarray(context["g_mag"])-gate_centres[gate],-2.5,2.5)
    mu = (np.asarray(context["mu"])-983)/983
    year = (np.asarray(context["year"])-2017.5).clip(-3,3)
    d = np.clip(np.asarray(context["ac_rate"]),-1.2,1.2)*TEXP[gate]
    width = np.log1p(d*d/6)
    sign = d/2
    one = np.ones(n)
    blocks = []
    priors = []

    def add(group, groups, cols, penalty):
        values = np.column_stack(cols)
        index = np.arange(n).repeat(values.shape[1])
        column = (values.shape[1]*group[:,None]+np.arange(values.shape[1])).ravel()
        blocks.append(sparse.csr_matrix((values.ravel(), (index, column)), shape=(n,groups*values.shape[1])))
        priors.extend([penalty]*(groups*values.shape[1]))

    f = [one, color, mag]
    add(np.zeros(n,int),1,f+[color*color,mag*mag],.25)
    add(gate,16,f,1.)
    add(unit,112,[one, color, mu],1.)
    if model != "gate":
        p=[width, sign, width*width, width*color, width*mag]
        add(fov-1,2,p,.25)
        add(unit,112,[width,sign],1.25)
    if model=="full":
        add(fov-1,2,[mu,mu*mu,year,year*year,mu*width,year*width,color*year],.7)
        add(unit,112,[mu*width,year,year*width,year<2016-2017.5,year>=2019-2017.5],2.)
    return sparse.hstack(blocks, format="csr"), np.array(priors)


def cdf_coordinates(grid, delta):
    t = (delta-grid[0])/(grid[1]-grid[0])
    index = np.floor(np.clip(t,0,len(grid)-2)).astype(np.intp)
    return index, np.clip(t-index,0.,1.)


class MotionCorrectedPSF(BrightWindowPSF):
    """WC0 AF2–9 with an exposure-dependent profile. AL and AC are in mas.

    Requires the measured AC rate in pixels per second. Width changes are
    measured from isolated stars and applied to the AC aperture integral.
    Flux is conserved before cropping.
    """
    requires_ac_rate = True

    def __init__(self, calibration, base=None, *, model=None, integrate_motion=False):
        super().__init__(base)
        self.integrate_motion = integrate_motion
        with np.load(calibration,allow_pickle=False) as data:
            self.response_model = data["selected"].item() if model is None else model
            self.coefficients = data[self.response_model]
        self.integral = np.empty_like(self.conditional)
        factor = int(round(1/(self.ac_pixels[1]-self.ac_pixels[0])))
        for phase in range(factor):
            self.integral[...,phase::factor,:] = np.cumsum(self.conditional[...,phase::factor,:],axis=-2)
        self.ac_edge = (self.ac_pixels+.5)*AC_PITCH
        self.ac_spacing = self.ac_edge[1]-self.ac_edge[0]
        if integrate_motion:
            self.antiderivative = np.zeros_like(self.integral)
            trapezoids=(self.integral[...,:-1,:]+self.integral[...,1:,:])*(.5*self.ac_spacing)
            self.antiderivative[...,1:,:] = np.cumsum(trapezoids,axis=-2)

    def evaluate(self, al, ac, *, row, ccd, fov, gate, mu, year, nu, g_mag, ac_rate, integrate_motion=None):
        motion=self.integrate_motion if integrate_motion is None else integrate_motion
        x,z=np.broadcast_arrays(np.asarray(al,float),np.asarray(ac,float))
        original=x.shape
        if len(original)<2 or not np.isfinite(x+z).all():
            raise ValueError("Expected finite coordinates for each CCD window")
        n=len(x)
        x,z=x.reshape(n,-1),z.reshape(n,-1)
        kk=dict(row=row,ccd=ccd,fov=fov,gate=gate,mu=mu,year=year,nu=nu,g_mag=g_mag,ac_rate=ac_rate)
        kw={k:np.broadcast_to(np.asarray(v,float),(n,)) for k,v in kk.items()}
        for k in ("row","ccd","fov","gate"):
            if not np.isfinite(kw[k]).all() or not np.equal(np.floor(kw[k]),kw[k]).all():
                raise ValueError("Invalid CCD settings")
            kw[k]=kw[k].astype(int)
        if not (np.isin(kw["row"],np.arange(1,8)).all() and np.isin(kw["ccd"],np.arange(2,10)).all()
                and np.isin(kw["fov"],[1,2]).all() and np.isin(kw["gate"],self.gates).all()):
            raise ValueError("Unsupported CCD or gate")
        if not np.isfinite(np.column_stack(list(kw.values()))).all():
            raise ValueError("Finite window and source metadata are required")
        unit=((kw["row"]-1)*8+kw["ccd"]-2)*2+kw["fov"]-1
        gate=kw["gate"]
        if not np.isfinite(self.support[unit,gate,0]).all():
            raise ValueError("Detector and gate missing in underlying PSF calibration")
        cov,_=design(kw,self.gate_centres,self.response_model)
        dal,dac,log_scale=(cov@self.coefficients).T
        x=x-np.clip(dal,-6,6)[:,None]
        scale=np.exp(np.clip(log_scale,-.8,.8))[:,None]
        if motion:
            ref,_=design(dict(kw,ac_rate=np.zeros(n)),self.gate_centres,self.response_model)
            scale=np.exp(np.clip(ref@self.coefficients[:,2],-.8,.8))[:,None]
            drift=np.abs(kw["ac_rate"]*TEXP[gate])*AC_PITCH/scale[:,0]
        centre=np.clip(dac,-80.,80.)[:,None]
        year=kw["year"];mu=kw["mu"];nu=kw["nu"];g_mag=kw["g_mag"]
        base=np.column_stack([np.ones(n),np.clip((nu-1.45)/.15,-3,3),np.clip((mu-983)/600,-3,3),
                              year<2016,(year>=2016)&(year<2017.5),year>=2019,gate==0,gate==12])
        A=interpolate(self.along_grid,phase_normalize(np.einsum("ni,nij->nj",base,self.along[unit])),x)
        j,w=cdf_coordinates(self.al_pixels*AL_PITCH,x)
        gi=np.select([gate==0,gate==4,gate==12],[0,1,2],default=3)[:,None]
        colour=np.clip((nu-self.colour_nodes[0])/np.ptp(self.colour_nodes),0,1)
        dm=g_mag-self.gate_centres[gate] if self.use_magnitude else np.zeros(n)
        mag=np.clip((dm-self.mag_residual_nodes[0])/np.ptp(self.mag_residual_nodes),0,1)

        def sample(table,ci,mi,i):
            return ((1-w)*table[unit[:,None],gi,ci,mi,i,j] + w*table[unit[:,None],gi,ci,mi,i,j+1])

        def cumulative(bound, exposure=False):
            i,f=cdf_coordinates(self.ac_edge,bound)
            cdf=np.zeros_like(bound)
            for ci,p in enumerate((1-colour,colour)):
                for mi,q in enumerate((1-mag,mag)):
                    prev=sample(self.integral,ci,mi,i)
                    step=sample(self.integral,ci,mi,i+1)-prev
                    if exposure:
                        integral=sample(self.antiderivative,ci,mi,i)
                        value=integral+self.ac_spacing*(f*prev+.5*f*f*step)
                    else:
                        value=prev+f*step
                    cdf+=(p*q)[:,None]*value
            if exposure:
                return np.where(bound<self.ac_edge[0],0.,cdf+np.maximum(bound-self.ac_edge[-1],0.))
            return np.where(bound>=self.ac_edge[-1],1.,np.where(bound<self.ac_edge[0],0.,cdf))

        def aperture(bound):
            z0=(bound-centre)/scale
            base=cumulative(z0)
            if motion:
                delta=drift[:,None]
                ext=cumulative(z0+.5*delta,True)-cumulative(z0-.5*delta,True)
                return np.where(delta>.1,ext/np.maximum(delta,.1),base)
            return base

        high=aperture(z+.5*AC_PITCH)
        low=aperture(z-.5*AC_PITCH)
        return (A*np.clip(high-low,0,1)).reshape(original)



class CalibratedBrightWindowPSF(MotionCorrectedPSF):
    """Validated gate-specific response for full 18-by-12 WC0 windows.

    Use the actual detector, gate and AC rate. Model parameters and the
    choice of rate correction for each gate were frozen on development
    stars before the independent tests. The detector/gate support is inherited
    from the measured baseline. The central profile of saturated exposures is
    outside its calibration.
    """

    def __init__(self, calibration=None, base=None):
        if calibration is None:
            calibration=Path(__file__).resolve().parents[1]/"data"/"dr4_motion_psf_v1.npz"
        super().__init__(calibration,base,model="full",integrate_motion=True)
        with np.load(calibration,allow_pickle=False) as data:
            self.selection = {int(g):str(name) for g,name in zip(data["gates"],data["methods"])}

    def evaluate(self, al, ac, *, row, ccd, fov, gate, mu, year, nu, g_mag, ac_rate):
        x,z=np.broadcast_arrays(np.asarray(al,float),np.asarray(ac,float))
        if x.ndim<2 or len(x)==0:
            raise ValueError("Supply one or more native CCD windows")
        meta=dict(row=row,ccd=ccd,fov=fov,gate=gate,mu=mu,year=year,nu=nu,g_mag=g_mag,ac_rate=ac_rate)
        meta={k:np.broadcast_to(v,(len(x),)) for k,v in meta.items()}
        if not np.isin(meta["gate"],list(self.selection)).all():
            raise ValueError("Unsupported gate in bright DR4 calibration")
        methods = np.array([self.selection[int(g)] for g in meta["gate"]])
        out=np.empty_like(x)
        for method in np.unique(methods):
            use=methods==method
            m={k:v[use] for k,v in meta.items()}
            if method=="baseline":
                m.pop("ac_rate")
                out[use]=BrightWindowPSF.evaluate(self,x[use],z[use],**m)
            else:
                out[use]=super().evaluate(x[use],z[use],**m,integrate_motion=(method=="integrated"))
        return out
