import rebound
import numpy as np
from numpy.linalg import norm
import astropy
import astropy.units as u
from dev.astromet import astromet
from tqdm import tqdm
import time
import zplots as zpl
import matplotlib as mpl
import matplotlib.pyplot as plt

G_default=astropy.constants.G.to(u.Msun**-1 * u.AU**3 * u.yr**-2).value

# notes: 
# not currently consistent about q<1 for third!=0 (particularly in case m0<m1,m2)

def runsim(Q,q,beta,ec,Omc,ic,omc,ab,eb,Omb,ib,omb,phase,m=1,G=G_default,kbegin=5,kend=10,recordpos=False,showplots=False,inttimemax=10):
    # code to be run every step of the simulation
    def heartbeat(sim_pointer):
        sim = sim_pointer.contents
        
        p0=sim.particles[0]
        p1=sim.particles[1]
        p2=sim.particles[2]

        rs=np.vstack([np.array([p0.x,p0.y,p0.z]),np.array([p1.x,p1.y,p1.z]),np.array([p2.x,p2.y,p2.z])]).T
        vs=np.vstack([np.array([p0.vx,p0.vy,p0.vz]),np.array([p1.vx,p1.vy,p1.vz]),np.array([p2.vx,p2.vy,p2.vz])]).T
        
        P01=period(qijs[2],rs[:,1]-rs[:,0],vs[:,1]-vs[:,0],m=mijs[2],G=G,return_tdyn=True)
        P02=period(qijs[1],rs[:,2]-rs[:,0],vs[:,2]-vs[:,0],m=mijs[1],G=G,return_tdyn=True)
        P12=period(qijs[0],rs[:,2]-rs[:,1],vs[:,2]-vs[:,1],m=mijs[0],G=G,return_tdyn=True)
        
        Ps=np.array([P12,P02,P01])
        if np.max(Ps)>0: # at least 1 bound orbit
            Ps[Ps<0]=np.max(Ps[Ps>0])-Ps[Ps<0] # bound orbits ordered by period, then unbound by t_dyn 
        else: # all unbound
            Ps=-Ps
        
        third=np.argmin(Ps)
        comps=inds[inds!=third]

        mc=ms[third]
        
        rb=rs[:,comps[-1]]-rs[:,comps[0]]
        vb=vs[:,comps[-1]]-vs[:,comps[0]]

        rc=np.sum(ms[comps]*rs[:,comps],axis=1)/np.sum(ms[comps])  - rs[:,third]
        vc=np.sum(ms[comps]*vs[:,comps],axis=1)/np.sum(ms[comps])  - vs[:,third]

        tnow=sim.t+t0
        old_tint=run['t_int'][-1]
        entry=np.hstack([tnow, state_to_elements(1/Qijs[third],rc,vc,m=(1+Q)*m,G=G), state_to_elements(qijs[third],rb,vb,m=mijs[third],G=G), third, old_tint])
        if recordpos==True:
            entry=np.hstack([entry,rs[:,0],vs[:,0],rs[:,1],vs[:,1],rs[:,2],vs[:,2]])
        run.add_row(entry)
        
        if (tnow>=run['t_int'][-1]) & (run['phic'][-1]<0): # if we're heading towards next encounter record estimated interaction time
            run['t_int'][-1]=tnow-astromet.phi_to_t(run['phic'][-1],run['rpc'][-1],run['ec'][-1],(1+Q)*m,G=G)
            
        # stop kend periods after last interaction
        # or if binary unbound and rb>1000*rpb
        # or give up on simulations that take longer than inttimemax seconds
        if (tnow>run['t_int'][-1]+kend*Ps[third]) |\
            ((tnow>run['t_int'][-1]) & (run['eb'][-1]>1) & (np.linalg.norm(rb)>1000*run['rpb'][-1])) |\
            (time.time()-start>inttimemax):
                sim.stop()

    m1=m/(1+q)
    m2=q*m/(1+q)
    m0=Q*m

    ms=np.array([m0,m1,m2])
    inds=np.array([0,1,2])

    # for third=k, qij=qijs[k]
    qijs=np.array([q,q*(Q*(1+q))**-1,(Q*(1+q))**-1]) # mij/mk
    mijs=np.array([m,m*(Q+q*(1+q)**-1),m*(Q+(1+q)**-1)]) # mi+mj
    Qijs=np.array([Q,(Q*(1+q)+q)**-1,q*(Q*(1+q)+1)**-1]) # mk/(mi+mj)

    r0,v0,r1,v1,r2,v2,elements,failstate=initial_state(Q,q,beta,ec,Omc,ic,omc,ab,eb,Omb,ib,omb,phase,m=m,G=G,k=kbegin)

    t0=elements[0]

    names=['t','rpc', 'ec', 'phic', 'Omc', 'ic', 'omc', 'rpb', 'eb', 'phib', 'Omb', 'ib', 'omb','third','t_int']
    if recordpos==True:
        names+=['x0','y0','z0','vx0','vy0','vz0','x1','y1','z1','vx1','vy1','vz1','x2','y2','z2','vx2','vy2','vz2']

    entry=np.hstack([elements,0])
    if recordpos==True:
        entry=np.hstack([entry,r0,v0,r1,v1,r2,v2])
    run=astropy.table.Table(entry,names=names)

    sim = rebound.Simulation()
    #sim.integrator='janus'
    if G==G_default: # currently only works for these units, or G=1
        sim.units=('Msun', 'yr', 'AU')
    sim.G = G

    sim.add(m=m0, x=r0[0], y=r0[1], z=r0[2], vx=v0[0], vy=v0[1], vz=v0[2])
    sim.add(m=m1, x=r1[0], y=r1[1], z=r1[2], vx=v1[0], vy=v1[1], vz=v1[2])
    sim.add(m=m2, x=r2[0], y=r2[1], z=r2[2], vx=v2[0], vy=v2[1], vz=v2[2])

    sim.heartbeat= heartbeat

    start=time.time()
    sim.integrate(np.inf)
    end=time.time()
    
    runtime=end-start
    if runtime>=10:
        failstate+=4

    exchanges=np.flatnonzero(run['third'][1:]!=run['third'][:-1])
    n_exchange=exchanges.size

    run['ac']=run['rpc']/(1-run['ec'])
    run['ab']=run['rpb']/(1-run['eb'])

    if showplots==True: 
        fig,grid=zpl.make_grid(2,2,figsize=(10,6),wspace=0.3)
        print('t0: ',elements[0],', f0: ',elements[3])
        print('Q: ',Q,', ec ',ec,' q ',q)
        print('beta: ',beta)

        nsteps=len(run)
        r0s,v0s,r1s,v1s,r2s,v2s=full_state(Q,q,run['rpc'],run['ec'],run['phic'],run['Omc'],run['ic'],run['omc'],run['rpb'],run['eb'],run['phib'],run['Omb'],run['ib'],run['omb'],third=run['third'],G=G,m=m)
        
        r12s=np.linalg.norm(r2s-r1s,axis=0)
        r01s=np.linalg.norm(r1s-r0s,axis=0)
        r02s=np.linalg.norm(r2s-r0s,axis=0)
        
        rbs=run['rpb']*(1+run['eb'])/(1+run['eb']*np.cos(run['phib']))
        rcs=run['rpc']*(1+run['ec'])/(1+run['ec']*np.cos(run['phic']))
        
        ax = plt.subplot(grid[0,:])
        ax.plot(run['t'],r12s/run['ab'][0],c='darkblue',label=r'$1,2$')
        ax.plot(run['t'],r01s/run['ab'][0],c='darkgreen',label=r'$0,1$')
        ax.plot(run['t'],r02s/run['ab'][0],c='darkred',label=r'$0,2$')
        ax.set_yscale('log')
        ax.set_xlabel(r'$t$')
        ax.set_ylabel(r'$r_{i,j}/a_{b0}$')
        ax.legend(title=r'$i,j$')
        xlim=ax.get_xlim()

        ax.set_title(r'$Q$ : '+zpl.sigstr(Q)+r', $q$ : '+zpl.sigstr(q)+r', $\beta$ : '+zpl.sigstr(beta)+r', $\cos(i_{b,0})$ : '+zpl.sigstr(np.cos(run['ib'][0])))

        cs=['darkblue','darkred','darkgreen']
        aexs=np.hstack([0,exchanges,len(run)]).astype(int)
        
        axe = plt.subplot(grid[1,0])
        axa = plt.subplot(grid[1,1])

        for ex in range(aexs.size-1):
            
            axe.plot(run['t'][aexs[ex]:aexs[ex+1]],run['eb'][aexs[ex]:aexs[ex+1]],c=cs[run['third'][aexs[ex]+1].astype(int)])
            axe.plot(run['t'][aexs[ex]:aexs[ex+1]],run['ec'][aexs[ex]:aexs[ex+1]],c=cs[run['third'][aexs[ex]+1].astype(int)],alpha=0.5)
            axa.plot(run['t'][aexs[ex]:aexs[ex+1]],run['ab'][aexs[ex]:aexs[ex+1]],c=cs[run['third'][aexs[ex]+1].astype(int)])
            #axa.plot(run['t'][aexs[ex]:aexs[ex+1]],run['ac'][aexs[ex]:aexs[ex+1]],c=cs[run['third'][aexs[ex]+1].astype(int)],alpha=0.5)
        axe.axhline(eb,c='k',ls='--')
        axe.set_ylim(0,1)
        axe.set_xlim(xlim)
        axe.set_ylabel(r'$e_b$')
        axe.set_xlabel(r'$t$')
        
        axa.axhline(1,c='k',ls='--')
        axa.set_xlim(xlim)
        axa.set_yscale('log')
        axa.set_ylabel(r'$a_b$')
        axa.set_xlabel(r'$t$')
        
        end=time.time()
        print('run took ',end-start,' seconds')
        plt.show()

    return run


# note - requires eb<1 initially! could consider other initial states in future
def initial_state(Q,q,beta,ec,Omc,ic,omc,ab,eb,Omb,ib,omb,phase,G=G_default,m=1,k=5,kmin=2):
    m1=m/(1+q)
    m2=q*m/(1+q)
    m0=Q*m
    
    Pb=2*np.pi*np.sqrt(ab**3 / (G*m))
    phib = astromet.t_to_phi(phase*Pb,ab*(1-eb),eb,m,G=G)
    
    rpc=ab*(Q**(1/3))/beta
    rpb=ab*(1-eb)

    if beta>=1: # if orbit passes through tidal radius use that as the ref. time
        if ((1+ec)/beta - 1)/ec<-1: # bound orbit has apoapse within tidal radius
            phic_t=np.pi/2 # could start just after apoapse, prefer s.l.r. as continuous with beta<1 case
        else:
            phic_t=np.arccos(((1+ec)/beta - 1)/ec) # phase at which pass through tidal radius
            if (phic_t<np.pi/2): # if rt small prefer semi-latus rectum
                phic_t=np.pi/2
    else: # else use semi-latus rectum
        phic_t=np.pi/2

    t_t = astromet.phi_to_t(phic_t,rpc,ec,m+m0,G=G)
    t0 = -(t_t + k*Pb) # tries to start k periods before phic_t


    if ec<1:
        ac=rpc/(1-ec)
        Pc=2*np.pi*np.sqrt(ac**3 / (G*(m+m0)))
        if np.abs(t0)>(Pc/2): # start time for bound orbits<=prev apoapse
            t0=-0.9999*Pc/2 # 0.9999 avoids bad solutions at exactly f_0=pi

    
    phic=astromet.t_to_phi(t0,rpc,ec,m+m0,G=G)
    #print('phic: ',phic)
    r0,v0,r1,v1,r2,v2=full_state(Q,q,rpc,ec,phic,Omc,ic,omc,rpb,eb,phib,Omb,ib,omb,m=m,G=G)

    P01=period(m1/m0,r1-r0,v1-v0,m=m0+m1,G=G)
    P02=period(m2/m0,r2-r0,v2-v0,m=m0+m2,G=G)
    P12=period(q,r2-r1,v2-v1,m=m,G=G)

    failstate=0
    if (P12>P01) | (P12>P02): failstate+=1 # wrong initial binary
    if kmin*P12>np.abs(t0): failstate+=2 # less than kmin binary periods before close interaction
    
    elements=np.array([t0,rpc,ec,phic,Omc,ic,omc,rpb,eb,phib,Omb,ib,omb,0])

    return r0,v0,r1,v1,r2,v2,elements,failstate

def full_state(Q0,q0,rpc,ec,phic,Omc,ic,omc,rpb,eb,phib,Omb,ib,omb,third=0,m=1,G=G_default,index='orig'):
    if hasattr(third,'__len__')==False:
        third=np.array([third])
      
    nthirds=third.size
    Qs=np.zeros(nthirds)
    qs=np.zeros(nthirds)
    mbs=np.zeros(nthirds)

    Qs[third==0]=Q0
    qs[third==0]=q0
    mbs[third==0]=m

    Qs[third==1]=1/(q0 + Q0*(1+q0))
    qs[third==1]=q0/(Q0*(1+q0))
    mbs[third==1]=m*(Q0+q0/(1+q0))

    Qs[third==2]=q0/(1 + Q0*(1+q0))
    qs[third==2]=1/(Q0*(1+q0))
    mbs[third==2]=m*(Q0+1/(1+q0))

    # t-third, p-primary, s-secondary
    drp, dvp, drs, dvs = elements_to_state(qs,rpb,eb,phib,Omb,ib,omb,m=mbs,G=G)
    rt, vt, rc, vc = elements_to_state(1/Qs,rpc,ec,phic,Omc,ic,omc,m=m*(1+Q0),G=G)

    rp ,vp, rs, vs = drp+rc, dvp+vc, drs+rc, dvs+vc
    if index=='rel':
        return np.squeeze(rt),np.squeeze(vt),np.squeeze(rp),np.squeeze(vp),np.squeeze(rs),np.squeeze(vs)
    if index=='orig':
        if len(rt.shape)==1:
            rt,vt,rp,vp,rs,vs=rt[:,None],vt[:,None],rp[:,None],vp[:,None],rs[:,None],vs[:,None]
        r0,v0,r1,v1,r2,v2=np.zeros_like(rt),np.zeros_like(rt),np.zeros_like(rt),np.zeros_like(rt),np.zeros_like(rt),np.zeros_like(rt)

        r0[:,third==0]=rt[:,third==0]
        v0[:,third==0]=vt[:,third==0]
        r1[:,third==0]=rp[:,third==0]
        v1[:,third==0]=vp[:,third==0]
        r2[:,third==0]=rs[:,third==0]
        v2[:,third==0]=vs[:,third==0]

        r0[:,third==1]=rp[:,third==1]
        v0[:,third==1]=vp[:,third==1]
        r1[:,third==1]=rt[:,third==1]
        v1[:,third==1]=vt[:,third==1]
        r2[:,third==1]=rs[:,third==1]
        v2[:,third==1]=vs[:,third==1]

        r0[:,third==2]=rp[:,third==2]
        v0[:,third==2]=vp[:,third==2]
        r1[:,third==2]=rs[:,third==2]
        v1[:,third==2]=vs[:,third==2]
        r2[:,third==2]=rt[:,third==2]
        v2[:,third==2]=vt[:,third==2]
        
        return np.squeeze(r0),np.squeeze(v0),np.squeeze(r1),np.squeeze(v1),np.squeeze(r2),np.squeeze(v2)



def E_L(q, r, v, m=1, G=G_default):
    m1=m/(1+q)
    m2=q*m/(1+q)
    if len(r.shape)==1:
        r,v=r[:,None],v[:,None]
    mu = m1*m2/(m1+m2)
    E = np.squeeze(0.5*mu*np.linalg.norm(v,axis=0)**2-G*m1*m2/np.linalg.norm(r,axis=0))
    L = mu*np.cross(r,v,axis=0)
    
    return E, np.squeeze(L[0,:]), np.squeeze(L[1,:]), np.squeeze(L[2,:])
   

def period(q,r,v,m=1,G=G_default,return_tdyn=False):
    if len(r.shape)==1:
        r,v=r[:,None],v[:,None]
    m1=m/(1+q)
    m2=q*m/(1+q)
    mu = m1*m2/(m1+m2)
    E = 0.5*mu*np.linalg.norm(v,axis=0)**2-G*m1*m2/np.linalg.norm(r,axis=0)
    #print('E: ',E)
    P=np.zeros_like(E)
    if return_tdyn:
        P[E>0]=-2*np.pi*np.sqrt(np.linalg.norm(r,axis=0)**3/(G*(m1+m2)))
    else:
        P[E>0]=np.inf
    P[E<0]=2*np.pi*np.sqrt(((-G*m1*m2/(2*E[E<0]))**3)/(G*(m1+m2)))
    #print('P: ',P)
    return P

def state_to_elements(q, r, v, m=1, G=G_default):
    if len(r.shape)==1:
        r,v=r[:,None],v[:,None]
    m1=m/(1+q)
    m2=q*m/(1+q)
    mu=m1*m2/(m1+m2)
    rs=np.linalg.norm(r,axis=0)
    vs=np.linalg.norm(v,axis=0)
    
    vrs=np.sum(r*v,axis=0)/rs
    
    E, Lx, Ly, Lz = E_L(q, r, v, m=m,G=G)
    L=np.sqrt(Lx**2+Ly**2+Lz**2)
    a=-G*m1*m2/(2*E)
    
    e=np.sqrt(1+(2*E*(L**2))/((G**2)*(m1**2)*(m2**2)*mu))
    rp=(L**2)/(G*m1*m2*mu*(1+e))
    c_phi=(rp*(1+e)/(e*rs)-1/e)
    
    s_phi=1/e*(np.sqrt(1+2*e*c_phi+e**2))*vrs/vs
    phi=np.arctan2(s_phi,c_phi)

    rx=r[0,:]/rs
    ry=r[1,:]/rs
    rz=r[2,:]/rs

    z1=Lx/np.sqrt(Lx**2+Ly**2+Lz**2)
    z2=Ly/np.sqrt(Lx**2+Ly**2+Lz**2)
    z3=Lz/np.sqrt(Lx**2+Ly**2+Lz**2)

    x1=rx*np.cos(phi)+(ry*z3-z2*rz)*np.sin(phi)
    x2=ry*np.cos(phi)+(rz*z1-z3*rx)*np.sin(phi)
    x3=rz*np.cos(phi)+(rx*z2-z1*ry)*np.sin(phi)

    y1=z2*x3-z3*x2
    y2=z3*x1-z1*x3
    y3=z1*x2-z2*x1

    i=np.arctan2(np.sqrt(z1**2+z2**2),z3)
    om=np.arctan2(x3,y3)
    Om=np.arctan2(z1,-z2)

    return np.squeeze(np.vstack([rp, e, phi, Om, i, om]))

# position of primary and secondary from orbital elements
def elements_to_state(q,rperi,e,phi,Om,i,om,m=1,G=G_default):
    rpb,vpb,rsb,vsb=binary_frame(q, rperi, e, phi, m=m,G=G)
    if len(rpb.shape)==1:
        rpb,vpb,rsb,vsb=rpb[:,None],vpb[:,None],rsb[:,None],vsb[:,None]
    X,Y,Z=inertial_frame(Om, i, om)
    if len(X.shape)==1:
        X,Y,Z=X[:,None],Y[:,None],Z[:,None]

    rp = np.squeeze(rpb[0,:]*X + rpb[1,:]*Y + rpb[2,:]*Z)
    vp = np.squeeze(vpb[0,:]*X + vpb[1,:]*Y + vpb[2,:]*Z)

    rs = np.squeeze(rsb[0,:]*X + rsb[1,:]*Y + rsb[2,:]*Z)
    vs = np.squeeze(vsb[0,:]*X + vsb[1,:]*Y + vsb[2,:]*Z)

    return rp,vp,rs,vs

# position of masses in binary frame (little sketchy for unbound orbits (a<0))
def binary_frame(q, rperi, e, phi, m=1, G=G_default):
    r=np.squeeze(rperi*(1+e)/(1+e*np.cos(phi))*np.vstack([np.cos(phi), np.sin(phi), 0.*phi]))
    rp=-(q/(1+q))*r
    rs=+(1/(1+q))*r

    v=np.squeeze(np.sqrt(G*m/(rperi*(1+e)))*np.vstack([-np.sin(phi), (np.cos(phi)+e), 0.*phi]))
    vp=-(q/(1+q))*v
    vs=+(1/(1+q))*v

    return rp, vp, rs, vs

# unit vectors of the binary frame (X,Y,Z) in inertial frame
# any input can be scalar or vector (vectors must be same length)
def inertial_frame(Om, i, om):
    
    # because not all expressions contain all elements need to check
    # what size we want output to be and enforce it
    if hasattr(Om+om+i,'__len__'):
        template=np.ones((1,(Om+om+i).size))
    else: template=np.ones(1)

    x1=(np.cos(Om)*np.cos(om)-np.sin(Om)*np.cos(i)*np.sin(om))*template
    x2=(np.sin(Om)*np.cos(om)+np.cos(Om)*np.cos(i)*np.sin(om))*template
    x3=(np.sin(i)*np.sin(om))*template
    X=np.squeeze(np.vstack([x1, x2, x3]))

    y1=(-np.cos(Om)*np.sin(om)-np.sin(Om)*np.cos(i)*np.cos(om))*template
    y2=(-np.sin(Om)*np.sin(om)+np.cos(Om)*np.cos(i)*np.cos(om))*template
    y3=(np.sin(i)*np.cos(om))*template
    Y=np.squeeze(np.vstack([y1, y2, y3]))

    z1=(np.sin(Om)*np.sin(i))*template
    z2=(-np.cos(Om)*np.sin(i))*template
    z3=(np.cos(i))*template
    Z=np.squeeze(np.vstack([z1, z2, z3]))

    return X,Y,Z






def hillsmechrun(phi,beta,eb,ec,Omega,inc,omega,Q=4e6,q=1/3):
    ts,fs,xs,ys,zs,vxs,vys,vzs=hillsmech.integrate(phi,beta,eb,ec,omega,inc,Omega)
    #print(ts.size)
    r0cs,v0cs,r01s,v01s,r02s,v02s=\
            hillsmech.states(beta,ec,fs,xs,ys,zs,vxs,vys,vzs,q=q,Q=Q)
    r12s=r02s-r01s
    v12s=v02s-v01s
    
    el_12s=tpob.state_to_elements(q,r12s,v12s,G=1)
    el_01s=tpob.state_to_elements(1/(Q*(1+q)),r01s,v01s,G=1,m=(1+(1/Q))*Q)
    el_02s=tpob.state_to_elements(q/(Q*(1+q)),r02s,v02s,G=1,m=(1+(q/Q))*Q)
    el_0cs=tpob.state_to_elements(1/Q,r0cs,v0cs,G=1,m=(1+(1+q)/Q)*Q)

    run=astropy.table.Table()
    run['t']=ts
    elementnames=['a', 'e', 'phi', 'Om', 'i', 'om']
    for i in range(len(elementnames)): run[elementnames[i]+'12']=el_12s[i,:]
    for i in range(len(elementnames)): run[elementnames[i]+'01']=el_01s[i,:]
    for i in range(len(elementnames)): run[elementnames[i]+'02']=el_02s[i,:]
    for i in range(len(elementnames)): run[elementnames[i]+'0c']=el_0cs[i,:]

    run['r12']=np.linalg.norm(r12s,axis=0)
    run['v12']=np.linalg.norm(v12s,axis=0)
    run['r0c']=np.linalg.norm(r0cs,axis=0)
    run['v0c']=np.linalg.norm(v0cs,axis=0)
    return run

