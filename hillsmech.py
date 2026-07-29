import numpy as np
import scipy
import astropy
import astropy.table
from tqdm import tqdm
#import astromet
#from dev.astromet import astromet
import os
import time

def system_of_equations(variables,t,ec):
    x, u, y, v, z, w, f = variables
    r=np.sqrt(x**2 + y**2 + z**2)
    dxdt = u
    dydt = v
    dzdt = w
    dudt = ((1+ec*np.cos(f))**3)/((1+ec)**3)*((-x + 3 * (x*np.cos(f) + y*np.sin(f))*np.cos(f)))- (x)/(r**3)
    dvdt = ((1+ec*np.cos(f))**3)/((1+ec)**3)*((-y + 3 * (x*np.cos(f) + y*np.sin(f))*np.sin(f))) - (y)/(r**3)
    dwdt = ((1+ec*np.cos(f))**3)/((1+ec)**3)*(-z) - (z)/(r**3)
    dfdt = ((1+ec)**(-3/2))*((1+ec*np.cos(f))**2)
    return [dxdt, dudt, dydt, dvdt, dzdt, dwdt, dfdt]

# Going from anomaly to time
def f_to_t(f,ec,tPeri=0):
    if ec==1:
        t = (np.sqrt(2)/3)*np.tan(f/2)*(3+(np.tan(f/2)**2))
    if ec<1:
        eta = np.arctan2(np.sin(f)*np.sqrt(1-ec**2),ec+np.cos(f))
        t = ((1-ec)**(-3/2))*(eta-ec*np.sin(eta))
    if ec>1:
        eta = np.arctanh((np.sin(f)*np.sqrt(ec**2-1))/(ec+np.cos(f)))
        t = ((ec-1)**(-3/2))*(ec*np.sinh(eta)-eta)
    return t+tPeri

# Going from time (in units tau_s) to anomaly
def t_to_f(t,ec,tPeri=0):
    if ec==1:
        tau=(1+ec)**(3/2)
        f=findPhisParabolic(t,tau,tPeri=tPeri)
    if ec<1:
        tau=2*np.pi*(1-ec)**(-3/2) #np.sqrt((rp/(1-ec))**3 /(G*m*Q))
        norbit=np.floor(0.5+(t-tPeri)/tau)
        eta=findEtas(t,tau,ec,tPeri=tPeri)
        cphi=(np.cos(eta)-ec)/(1-ec*np.cos(eta))
        sphi=np.sqrt(1-ec**2)*np.sin(eta)/(1-ec*np.cos(eta))
        f=np.arctan2(sphi,cphi)+2*np.pi*norbit
    if ec>1:
        tau=2*np.pi*(ec-1)**(-3/2) #np.sqrt(np.abs(rp/(1-ec))**3 /(G*m*Q))
        zeta=findEtasHyperbolic(t,tau,ec,tPeri=tPeri)
        cphi=(ec-np.cosh(zeta))/(ec*np.cosh(zeta)-1)
        sphi=np.sqrt(ec**2-1)*np.sinh(zeta)/(ec*np.cosh(zeta)-1)
        f=np.arctan2(sphi,cphi)
    return f

    # next three functions copied and pasted from astromet
def findEtas(ts, period, ecc, tPeri=0, N_it=10, precision=1e-5):
    # finds eccentric anomaly with iterative Halley's method
    phase=2*np.pi*(((ts-tPeri)/period) ) # deleted a %1 from brackets (24/10/23) - hope nothing breaks!

    sph=np.sin(phase)
    cph=np.cos(phase)
    # initial guess expanding to third order in eccentricity
    eta=phase + ecc*sph + (ecc**2)*sph*cph + 0.5*(ecc**3)*sph*(3*(cph**2)-1)
    deltaeta=1

    it=0
    while ((np.max(np.abs(deltaeta))>precision) & (it<N_it)):
    # Halley's method
        it+=1
        sineta=np.sin(eta)
        coseta=np.cos(eta)
        f  = eta - ecc*sineta - phase
        df = 1.  - ecc*coseta
        d2f= ecc*sineta
        deltaeta  = -f*df / (df*df - 0.5*f*d2f)
        eta      += deltaeta
    # since the Halley method converges cubically, a correction < precision=1e-5 at the current iteration
    # implies that it would be <~1e-15 at the next iteration, which is beyond the precision limit
    return eta

def findEtasHyperbolic(ts, tau, ecc, tPeri=0, N_it=10, precision=1e-5):
    # finds eccentric anomaly for unbound orbits with modified iterative Halley's method
    # initial guess
    phase=2*np.pi*(ts-tPeri)/tau
    zeta=np.arcsinh(phase/ecc)

    deltazeta=1

    it=0
    while ((np.max(np.abs(deltazeta))>precision) & (it<N_it)):
    # Halley's method
        it+=1
        sinhzeta=np.sinh(zeta)
        coshzeta=np.cosh(zeta)
        f  = ecc*sinhzeta - zeta - phase
        df = ecc*coshzeta - 1.
        d2f= ecc*sinhzeta
        deltazeta  = -f*df / (df*df - 0.5*f*d2f)
        zeta      += deltazeta
    # since the Halley method converges cubically, a correction < precision=1e-5 at the current iteration
    # implies that it would be <~1e-15 at the next iteration, which is beyond the precision limit
    return zeta

def findPhisParabolic(ts,tau,tPeri=0, N_it=10, precision=1e-5):
    alpha=3*(ts-tPeri)/tau
    phi=np.sign(alpha)*np.arccos((1-alpha**2)/(1+alpha**2))
    deltaphi=1
    it=0
    while ((np.max(np.abs(deltaphi))>precision) & (it<N_it)):
    # Halley's method
        it+=1
        sinphi=np.sin(phi)
        cosphi=np.cos(phi)
        f  = sinphi*(2+cosphi)/((1+cosphi)**2) - alpha
        df = 3/(1+cosphi)**2
        d2f= 6*sinphi/(1+cosphi)**3
        deltaphi  = -f*df / (df*df - 0.5*f*d2f)
        phi      += deltaphi
    return phi


# Function to compute t0
def initial_time(beta,ec,N=5):
    P=2*np.pi*(beta**(3/2)) # in units tau_s
    if ec<1:
        if (1+ec)/(1-ec) < beta: # orbit apoapse < rt (not a very valid phys. sit.)
            #print('apoapse < r_t!!!')
            f_rt=np.pi/2

    # original version
    if beta>(1/3): # if orbit passes through 3*tidal radius use that as the ref. time
        if ((1+ec)/(3*beta) - 1)/ec<-1:
            f_rt=np.pi # 3rt is outside of apoapse, start at apoapse
        else:
            f_rt=np.arccos(((1+ec)/(3*beta) - 1)/ec) # phase at which pass through 3*tidal radius
    else: # else use 0
        f_rt=0

    # modified to agree with tpob
    if beta>=1: # if orbit passes through tidal radius use that as the ref. time
        if ((1+ec)/beta - 1)/ec<-1: # bound orbit has apoapse within tidal radius
            f_rt=np.pi/2 # could start just after apoapse, prefer s.l.r. as continuous with beta<1 case
        else:
            f_rt=np.arccos(((1+ec)/beta - 1)/ec) # phase at which pass through tidal radius
            if (f_rt<np.pi/2): # if rt small prefer semi-latus rectum
                f_rt=np.pi/2
    else: # else use semi-latus rectum
        f_rt=np.pi/2

    t_rt = f_to_t(f_rt,ec)
    tspan = t_rt + N*P

    # THIS PERIOD SHOULD BE Pc!!!!
    if ec<1:
        if tspan>(P/2): # start time for bound orbits<=prev apoapse
            tspan=0.9999*P/2 # 0.9999 avoids bad solutions at exactly f_0=pi
    
    t0=-tspan
    return t0

# Function to introduce time steps (in units of tau_s)
def time_steps(beta,ec,epsilon=0.01,N=5,f0=None,n_flinear=100):
    P=2*np.pi*(beta**(3/2)) # in units tau_s

    if f0==None:
        t0=initial_time(beta,ec,N=N)
        f0=t_to_f(t0,ec)

    print(t0,f0)

    fs=[f0]

    while (fs[-1] < -fs[0]):
        dt_dyn=2*np.pi*np.sqrt(((1+ec)/(1+ec*np.cos(fs[-1])))**3) # in units tau_s
        dt=epsilon*(P*dt_dyn)/(P+dt_dyn)
        fdot=((1+ec)**(-3/2))*((1+ec*np.cos(fs[-1]))**2) # in units tau_s**-1
        fs.append(fs[-1]+dt*(fdot))

    fs=np.array(fs)
    # add linearly spaced f values to make sure well sampled near periapse
    fs=np.sort(np.hstack([fs,np.linspace(fs[0],fs[-1],n_flinear+2)[1:-1]]))
    ts=f_to_t(fs,ec)

    return ts,fs


# returns unit vectors xhat, yhat and zhat, specified by orbital elements
def unitvectors(Omega,inc,omega):
    sO,cO,si,ci,so,co=np.sin(Omega),np.cos(Omega),np.sin(inc),np.cos(inc),np.sin(omega),np.cos(omega)
    xi = cO*co - sO*ci*so
    xj = sO*co + cO*ci*so
    xk = si*so
    yi = -cO*so - sO*ci*co
    yj = -sO*so + cO*ci*co
    yk = si*co
    zi = sO*si
    zj = -cO*si
    zk = ci
    if hasattr(Omega, "__len__"):
        return np.vstack([xi,xj,xk]),np.vstack([yi,yj,yk]),np.vstack([zi,zj,zk])
    else:
        return np.hstack([xi,xj,xk]),np.hstack([yi,yj,yk]),np.hstack([zi,zj,zk])

# returns orbital elements Omega,inc,omega specified by unit vectors
def orbitalelements(xhats,yhats,zhats):
    single=0
    if len(xhats.shape)==1:
        single=1
        xhats,yhats,zhats=xhats[:,None],yhats[:,None],zhats[:,None]
    Omegas=np.arctan2(zhats[0,:],-zhats[1,:])
    incs=np.arctan2(np.sqrt(zhats[0,:]**2 + zhats[1,:]**2),zhats[2,:])
    omegas=np.arctan2(xhats[2,:],yhats[2,:])
    if single==0:
        return Omegas,incs,omegas
    else:
        return Omegas[0],incs[0],omegas[0]


# Function to integrate the EOM (encompasses both a circular and an eccentric binary orbit)
def integrate(phi,beta,eb,ec,omega,inc,Omega,epsilon=0.01,N=5,f0=None):
    #FINDING THE TIME STEPS
    ts,fs=time_steps(beta,ec,epsilon=epsilon,N=N,f0=f0)
    
     # phi is initial phase at fs[0]
    sphi=np.sin(phi)
    cphi=np.cos(phi)
    eta0 = np.arctan2(sphi*np.sqrt(1-eb**2),(cphi+eb))
    ce0, se0 = np.cos(eta0),np.sin(eta0)

    a_b=beta # in units lambda
    v_b=np.sqrt(1/beta) # in units lambda/tau

    x0 = a_b*(ce0-eb)
    y0 = a_b*np.sqrt(1-eb**2)*se0
    z0 = 0
    u0 = -v_b*se0/(1-eb*ce0)
    v0 = v_b*np.sqrt(1-eb**2)*ce0/(1-eb*ce0)
    w0 = 0

    xhat,yhat,zhat=unitvectors(Omega,inc,omega)

    x0_prime = x0*xhat[0]+y0*yhat[0]+z0*zhat[0] 
    y0_prime = x0*xhat[1]+y0*yhat[1]+z0*zhat[1]
    z0_prime = x0*xhat[2]+y0*yhat[2]+z0*zhat[2]
    
    u0_prime = u0*xhat[0]+v0*yhat[0]+w0*zhat[0]
    v0_prime = u0*xhat[1]+v0*yhat[1]+w0*zhat[1]
    w0_prime = u0*xhat[2]+v0*yhat[2]+w0*zhat[2] 

    result=scipy.integrate.odeint(system_of_equations,[x0_prime,u0_prime,y0_prime,v0_prime,z0_prime,w0_prime,fs[0]],ts,args=(ec,))
    return np.array(ts),np.array(result.T[6]),np.array(result.T[0]),np.array(result.T[2]),np.array(result.T[4]),np.array(result.T[1]), np.array(result.T[3]), np.array(result.T[5])

# Function to compute the position and velocity of the center of mass and two particles
def states(beta,ec,fs,xs,ys,zs,vxs,vys,vzs,q=1/3,Q=4e6):
    # r=r2-r1, q=m2/m1
    m=1
    G=1/m

    cs=np.cos(fs)
    ss=np.sin(fs)

    rp=Q**(1/3)
    vp=np.sqrt(G*m*Q*(1+ec)/rp)

    rcs=rp*(1+ec)/(1+ec*cs)
    vcs=vp*np.sqrt(1 + 2*ec*cs + ec**2)/(1+ec)

    xcs=rcs*cs
    ycs=rcs*ss
    vxcs=-vcs*ss/np.sqrt(1 + 2*ec*cs + ec**2)
    vycs=vcs*(ec+cs)/np.sqrt(1 + 2*ec*cs + ec**2)

    rcvecs=np.array([xcs,ycs,np.zeros_like(xcs)])
    vcvecs=np.array([vxcs,vycs,np.zeros_like(vxcs)])

    r1vecs=np.array([xcs-(q/(1+q))*xs,ycs-(q/(1+q))*ys,-(q/(1+q))*zs])
    r2vecs=np.array([xcs+(1/(1+q))*xs,ycs+(1/(1+q))*ys,(1/(1+q))*zs])
    v1vecs=np.array([vxcs-(q/(1+q))*vxs,vycs-(q/(1+q))*vys,-(q/(1+q))*vzs])
    v2vecs=np.array([vxcs+(1/(1+q))*vxs,vycs+(1/(1+q))*vys,(1/(1+q))*vzs])

    return rcvecs,vcvecs,r1vecs,v1vecs,r2vecs,v2vecs

def energies(beta,ec,fs,xs,ys,zs,vxs,vys,vzs,q=1/3,Q=4e6,returnapprox=True):
    m=1 # can drop m unit from calculations too (leaving here for readability)
    G=1/m # in units (m * lambda**3/tau**2), implied by time and length units after eq 6 of Sari+10
    m1=m/(1+q)
    m2=q*m/(1+q)
    mu_b=m1*m2/(m1+m2)

    rcvecs,vcvecs,r1vecs,v1vecs,r2vecs,v2vecs=states(beta,ec,fs,xs,ys,zs,vxs,vys,vzs,q=q,Q=Q)
    rcs=np.linalg.norm(rcvecs,axis=0)
    vcs=np.linalg.norm(vcvecs,axis=0)

    rvecs=np.array([xs,ys,zs])
    vvecs=np.array([vxs,vys,vzs])
    rs=np.linalg.norm(rvecs,axis=0)
    vs=np.linalg.norm(vvecs,axis=0)

    r1s=np.linalg.norm(r1vecs,axis=0)
    r2s=np.linalg.norm(r2vecs,axis=0)
    v1s=np.linalg.norm(v1vecs,axis=0)
    v2s=np.linalg.norm(v2vecs,axis=0)

    Ecs = m*(vcs**2)/2 - G*Q*(m**2)/rcs # in units lambda, tau and m (i.e. code units)
    Ebs = mu_b*(vs**2)/2 - G*mu_b*m/rs
    E1s = m1*(v1s**2)/2 - G*m1*Q*m/r1s
    E2s = m2*(v2s**2)/2 - G*m2*Q*m/r2s

    if returnapprox:
        E1as=Ecs[0]*(m1/m) - (q/(1+q)**2)*(((1+ec*np.cos(fs))/(1+ec))**3 * np.sum(rcvecs*rvecs,axis=0)+np.sum(vcvecs*vvecs,axis=0))
        E2as=Ecs[0]*(m2/m) + (q/(1+q)**2)*(((1+ec*np.cos(fs))/(1+ec))**3 * np.sum(rcvecs*rvecs,axis=0)+np.sum(vcvecs*vvecs,axis=0))
        return Ecs,Ebs,E1s,E2s,E1as,E2as
    else:
        return Ecs,Ebs,E1s,E2s

# Function to compute the binary properties and those of the CM orbit - now EVERYTHING in units m, lambda, tau (in dimensional combination)
def properties(beta,ec,fs,xs,ys,zs,vxs,vys,vzs,q=1/3,Q=4e6):
    m=1 # can drop m unit from calculations too (leaving here for readability)
    G=1/m # in units (m * lambda**3/tau**2), implied by time and length units after eq 6 of Sari+10
    m1=m/(1+q)
    m2=q*m/(1+q)

    mu_b=m1*m2/(m1+m2)

    rcvecs,vcvecs,r1vecs,v1vecs,r2vecs,v2vecs=states(beta,ec,fs,xs,ys,zs,vxs,vys,vzs,q=q,Q=Q)
    rcs=np.linalg.norm(rcvecs,axis=0)
    vcs=np.linalg.norm(vcvecs,axis=0)

    rvecs=np.array([xs,ys,zs])
    vvecs=np.array([vxs,vys,vzs])
    rs=np.linalg.norm(rvecs,axis=0)
    vs=np.linalg.norm(vvecs,axis=0)

    r1s=np.linalg.norm(r1vecs,axis=0)
    r2s=np.linalg.norm(r2vecs,axis=0)
    v1s=np.linalg.norm(v1vecs,axis=0)
    v2s=np.linalg.norm(v2vecs,axis=0)

    Ecs = m*(vcs**2)/2 - G*Q*(m**2)/rcs # in units lambda, tau and m (i.e. code units)
    Lcs = m*np.cross(rcvecs,vcvecs,axis=0)

    Ebs = mu_b*(vs**2)/2 - G*mu_b*m/rs

    Lbs=mu_b*np.cross(rvecs,vvecs,axis=0)
    Lbmags=np.linalg.norm(Lbs,axis=0)

    ebs=np.sqrt(1+2*Ebs*(Lbmags**2)/((G**2)*(m**2)*(mu_b**3))) # independent of q and Q!
    a_bs = -G*m1*m2/(2*Ebs)

    # finding phi_b
    rpbs=a_bs*(1-ebs)
    cps=(rpbs*(1+ebs)/rs - 1)/ebs
    sps=(np.sqrt(1 + 2*ebs*cps + ebs**2)*(xs*vxs + ys*vys + zs*vzs)/(rs*vs))/ebs
    phibs=np.arctan2(sps,cps)

    rhats=rvecs/rs
    zhats=Lbs/Lbmags
    xhats=rhats*cps + np.cross(rhats,zhats,axis=0)*sps
    yhats=np.cross(zhats,xhats,axis=0)
    Omegabs,incbs,omegabs=orbitalelements(xhats,yhats,zhats)

    # if we use these versions we don't even need to calc epsilon
    E1s = m1*(v1s**2)/2 - G*m1*Q*m/r1s
    L1s = m1*np.cross(r1vecs,v1vecs,axis=0)
    L1mags=np.linalg.norm(L1s,axis=0)
    a1s=-G*Q*m*m1/(2*E1s)
    e1s=np.sqrt(1+2*E1s*(L1mags**2)/((G**2)*(Q**2)*(m**2)*(m1**3)))
    rp1s=a1s*(1-e1s)
    cp1s=(rp1s*(1+e1s)/r1s - 1)/e1s
    sp1s=(np.sqrt(1 + 2*e1s*cp1s + e1s**2)*np.sum(r1vecs*v1vecs,axis=0)/(r1s*v1s))/e1s
    phi1s=np.arctan2(sp1s,cp1s)
    r1hats=r1vecs/r1s
    z1hats=L1s/L1mags
    x1hats=r1hats*cp1s + np.cross(r1hats,z1hats,axis=0)*sp1s
    y1hats=np.cross(z1hats,x1hats,axis=0)
    Omega1s,inc1s,omega1s=orbitalelements(x1hats,y1hats,z1hats)

    E2s = m2*(v2s**2)/2 - G*m2*Q*m/r2s
    L2s = m2*np.cross(r2vecs,v2vecs,axis=0)
    L2mags=np.linalg.norm(L2s,axis=0)
    a2s=-G*Q*m*m2/(2*E2s)
    e2s=np.sqrt(1+2*E2s*(L2mags**2)/((G**2)*(Q**2)*(m**2)*(m2**3)))
    rp2s=a2s*(1-e2s)
    cp2s=(rp2s*(1+e2s)/r2s - 1)/e2s
    sp2s=(np.sqrt(1 + 2*e2s*cp2s + e2s**2)*np.sum(r2vecs*v2vecs,axis=0)/(r2s*v2s))/e2s
    phi2s=np.arctan2(sp2s,cp2s)
    r2hats=r2vecs/r2s
    z2hats=L2s/L2mags
    x2hats=r2hats*cp2s + np.cross(r2hats,z2hats,axis=0)*sp2s
    y2hats=np.cross(z2hats,x2hats,axis=0)
    Omega2s,inc2s,omega2s=orbitalelements(x2hats,y2hats,z2hats)

    deltaEbs=Ebs-Ebs[0]
    deltaLs=Lbs-Lbs[:,0][:,None] # numpy is weird

    Ecs=Ecs-deltaEbs

    Lcs=Lcs-deltaLs
    Lcmags=np.linalg.norm(Lcs,axis=0)

    acs=-G*Q*(m**2)/(2*Ecs)
    ecs=np.sqrt(1+2*Ecs*(Lcmags**2)/((G**2)*(Q**2)*(m**5)))
    # can only calculate inc (b.c. inconsistant varying L_c and fixed traj.) and even that's a little scary
    rchats=rcvecs/rcs
    zchats=Lcs/Lcmags
    inccs=np.arctan2(np.sqrt(zchats[0,:]**2 + zchats[1,:]**2),zchats[2,:])

    # distances in unit lambda, velocities in lambda/tau
    return rs,vs,acs,ecs,inccs,a_bs,ebs,omegabs,incbs,Omegabs,phibs,a1s,e1s,omega1s,inc1s,Omega1s,phi1s,a2s,e2s,omega2s,inc2s,Omega2s,phi2s

# returns units of energy and velocity in temrs of lambda, tau, and m
def units(beta,lamb=1,tau=1,m=1,q=1/3,Q=4e6):
    # mass unit only appears in epsilon (and dissapears for specific energy)
    # so if we're primarily interested in velocity we can set it to any value
    m1=m/(1+q)
    m2=q*m/(1+q)
    G=(lamb**3)/(m*(tau**2))
    Eb0=-G*m1*m2/(2*beta)
    epsilon=-2*(Q**(1/3))*Eb0
    # Z - changed velocity unit, from sqrt(2*epsilon/m_ej) to sqrt(2*epsilon/m2)
    # so that it's not dependant on which particle ejected
    # nu_c,2 = nu_c | n_c,1=sqrt(q) nu_c | nu_c,C = sqrt(q/(1+q)) nu_c
    nu=np.sqrt(2*epsilon*(1+q)/(q*m))
    return epsilon,nu

# characteristic units of the binary
def binary_units(beta,lamb=1,tau=1,q=1/3,Q=4e6):
    m=1 # all factors of m cancel, so this is just here for readability
    a_b=beta*lamb
    G=(lamb**3)/(m*(tau**2)) # in code units
    mu=q*m/(1+q)

    alpha_B=2*Q*(m/mu)*a_b
    nu_B=np.sqrt(G*mu/(2*a_b))
    delta_B=(Q**(-2/3))*(mu/m)/(2*beta)
    eta_B=(Q**(-1/2))*(mu/m)*np.sqrt(beta)/4

    return alpha_B,nu_B,delta_B,eta_B

# characteristic units of the two disrupted stars
def disrupt_units(beta,lamb=1,tau=1,q=1/3,Q=4e6):
    Gamma_1=4*(Q**(1/3))*(1+q)
    Gamma_2=4*(Q**(1/3))*(1+q)/q
    alpha_B,nu_B,delta_B,eta_B=binary_units(beta,lamb=lamb,tau=tau,q=q,Q=Q)
    alpha_1=alpha_B/Gamma_1
    alpha_2=alpha_B/Gamma_2
    nu_1=nu_B*np.sqrt(Gamma_1)
    nu_2=nu_B*np.sqrt(Gamma_2)
    delta_1=delta_B*Gamma_1
    delta_2=delta_B*Gamma_2
    eta_1=0.5*eta_B*Gamma_1
    eta_2=0.5*eta_B*Gamma_2
    return alpha_1,alpha_2,nu_1,nu_2,delta_1,delta_2,eta_1,eta_2

def proj(phi,x,y,z):
    return (np.cos(phi)*x+np.sin(phi)*y)/np.sqrt(x**2 + y**2 +z**2)

def passage(phii,betai,ebi,eci,omegai,inci,Omegai,q=1/3,Q=4e6,epsilon=0.01,lambdai=1,taui=1,N=5,f0=None,
    performance_check=False,ab2_check=False,cm_sep_check=False,bin_sep_check=False,
    rmin_check=False,binding_check=False,rt_check=False,rt0_check=False):
    if performance_check==True: start=time.time()
    ts,fs,xs,ys,zs,vxs,vys,vzs=\
        integrate(phii,betai,ebi,eci,omegai,inci,Omegai,epsilon=epsilon,N=N,f0=f0)
    rs,vs,acs,ecs,inccs,a_bs,ebs,omegabs,incbs,Omegabs,phibs,a1s,e1s,omega1s,inc1s,Omega1s,phi1s,a2s,e2s,omega2s,inc2s,Omega2s,phi2s=\
        properties(betai,eci,fs,xs,ys,zs,vxs,vys,vzs,q=q,Q=Q)
    rcvecs,vcvecs,r1vecs,v1vecs,r2vecs,v2vecs=\
            states(betai,eci,fs,xs,ys,zs,vxs,vys,vzs)
    rcs=np.linalg.norm(rcvecs,axis=0)
    r1s=np.linalg.norm(r1vecs,axis=0)
    r2s=np.linalg.norm(r2vecs,axis=0)

    m=1
    G=1/m #just helpful for conistent units
    bound=0
    if ebs[-1]<1: # if binary bound record b+cm properties
        bound=1
        if acs[-1]<0: # for unbound systems record v_ej instead
            a1=np.sqrt(-G*Q*m/acs[-1])
        else:
            a1=acs[-1]
        e1=ecs[-1]
        inc1=inccs[-1]
        omega1=0 # we cannot find these as evolving L inconsistent with r_c and v_c
        Omega1=0
        a2=a_bs[-1]
        e2=ebs[-1]
        omega2=omegabs[-1]
        inc2=incbs[-1]
        Omega2=Omegabs[-1]
    else:
        if a1s[-1]<0:
            a1=np.sqrt(-G*Q*m/a1s[-1])
        else:
            a1=a1s[-1]
        e1=e1s[-1]
        omega1=omega1s[-1]
        inc1=inc1s[-1]
        Omega1=Omega1s[-1]

        if a2s[-1]<0:
            a2=np.sqrt(-G*Q*m/a2s[-1])
        else:
            a2=a2s[-1]
        e2=e2s[-1]
        omega2=omega2s[-1]
        inc2=inc2s[-1]
        Omega2=Omega2s[-1]
    betaf=(a_bs[-1]*(Q**(1/3)))/(acs[-1]*(1-ecs[-1]))
    rpf_rpi=acs[-1]*(1-ecs[-1])*Q**(-1/3)

    lambdaf=lambdai*rpf_rpi
    tauf=taui*(rpf_rpi**(3/2))

    output=[fs[0],bound,betaf,a1,e1,omega1,inc1,Omega1,a2,e2,omega2,inc2,Omega2,lambdaf,tauf]
    if performance_check==True:
        runtime=time.time()-start
        output+=[runtime]
    if ab2_check==True:
        # recording when ab=2*abi
        f2ab,eb2ab,proj2ab=-1,-1,-1
        if np.max(a_bs)>2*betai:
            ind=np.flatnonzero(a_bs>2*betai)[0]
            f2ab=fs[ind]
            eb2ab=ebs[ind]
            proj2ab=proj(phibs[ind],xs[ind],ys[ind],zs[ind])
        output=output+[f2ab,eb2ab,proj2ab]
    if cm_sep_check==True:
        output=output+[np.min(r1s),fs[np.argmin(r1s)],np.min(r2s),fs[np.argmin(r2s)]]
    if (bin_sep_check==True) | (rmin_check==True):
        output=output+[np.min(rs),fs[np.argmin(rs)]]
    if rmin_check==True:
        ind=np.argmin(rs)
        output+=[a_bs[ind],ebs[ind],proj(phibs[ind],xs[ind],ys[ind],zs[ind])]
    if binding_check==True:
        unbinds=np.flatnonzero((ebs[1:]>1) & (ebs[:-1]<1))
        rebinds=np.flatnonzero((ebs[1:]<1) & (ebs[:-1]>1))
        firstunbind=-1
        lastunbind=-1
        firstrebind=-1
        lastrebind=-1
        if unbinds.size>0:
            firstunbind=fs[unbinds[0]]
            lastunbind=fs[unbinds[-1]]
        if rebinds.size>0:
            firstrebind=fs[rebinds[0]]
            lastrebind=fs[rebinds[-1]]
        output+=[unbinds.size,rebinds.size,firstunbind,lastunbind,firstrebind,lastrebind]
    if rt_check==True:
        frt,abrt,ebrt,projrt=-1,-1,-1,-1
        if np.min(rcs-(Q**(1/3))*a_bs)<0:
            ind=np.flatnonzero(rcs<(Q**(1/3))*a_bs)[0]
            frt=fs[ind]
            abrt=a_bs[ind]
            ebrt=ebs[ind]
            projrt=proj(phibs[ind],xs[ind],ys[ind],zs[ind])
        output+=[frt,abrt,ebrt,projrt]
    if rt0_check==True:
        frt0,abrt0,ebrt0,projrt0=-1,-1,-1,-1
        if betai>1:
            ft=-np.arccos(((1+eci)/betai - 1)/eci)
            ind=np.argmin(np.abs(fs-ft))
            frt0=fs[ind]
            abrt0=a_bs[ind]
            ebrt0=ebs[ind]
            projrt0=proj(phibs[ind],xs[ind],ys[ind],zs[ind])
        output+=[frt0,abrt0,ebrt0,projrt0]
    if abmax_check==True:
        ind=np.argmax(a_bs)
        output+=[fs[ind],a_bs[ind],ebs[ind],proj(phibs[ind],xs[ind],ys[ind],zs[ind])]
    return output


def passages(phiis,betai,ebi,eci,omegai,inci,Omegai,q=1/3,Q=4e6,epsilon=0.01,lambdai=1,taui=1,f0=None,
    showprogress=True,performance_check=False,ab2_check=False,cm_sep_check=False,
    bin_sep_check=False,rmin_check=False,binding_check=False,
    rt_check=False,rt0_check=False,abmax_check=False,all_checks=False):

    inputnames=['Q','q','phii','betai','ebi','eci','omegai','inci','Omegai','lambdai','taui']
    outputnames=['fi','bound','betaf','a1','e1','omega1','inc1','Omega1','a2','e2','omega2','inc2','Omega2','lambdaf','tauf']

    if all_checks==True:
        performance_check,ab2_check,cm_sep_check,bin_sep_check,rmin_check,binding_check,rt_check,rt0_check=\
            True,True,True,True,True,True,True,True
    if performance_check==True:
        outputnames+=['runtime']
    if ab2_check==True:
        outputnames+=['fab2','ebab2','projab2']
    if cm_sep_check==True:
        outputnames+=['r1min','fr1min','r2min','fr2min']
    if (bin_sep_check==True) | (rmin_check==True):
        outputnames+=['rmin','frmin']
    if rmin_check==True:
        outputnames+=['abrmin','ebrmin','projrmin']
    if binding_check==True:
        outputnames+=['nunbind','nrebind','firstunbind','lastunbind','firstrebind','lastrebind']
    if rt_check==True:
        outputnames+=['frt','abrt','ebrt','projrt']
    if rt0_check==True:
        outputnames+=['frt0','abrt0','ebrt0','projrt0']
    if abmax_check==True:
        outputnames+=['fabmax','abmax','ebabmax','projabmax']

    names=inputnames+outputnames

    data=astropy.table.Table(np.zeros((len(phiis),len(names))),names=names)

    # if any inputs are single values make arrays of them
    inputs=[betai,ebi,eci,omegai,inci,Omegai,lambdai,taui,Q,q]
    for i in range(len(inputs)):
        if hasattr(inputs[i], "__len__")==False: inputs[i]=inputs[i]*np.ones_like(phiis)
    data['phii']=phiis
    data['betai']=inputs[0]
    data['ebi']=inputs[1]
    data['eci']=inputs[2]
    data['omegai']=inputs[3]
    data['inci']=inputs[4]
    data['Omegai']=inputs[5]
    data['lambdai']=inputs[6]
    data['taui']=inputs[7]
    data['Q']=inputs[8]
    data['q']=inputs[9]

    if showprogress==True:
        iterable=tqdm(range(len(phiis)))
    else:
        iterable=range(len(phiis))

    for i in iterable:
        data[i][outputnames]=passage(phiis[i],inputs[0][i],inputs[1][i],inputs[2][i],inputs[3][i],inputs[4][i],inputs[5][i],
                q=inputs[9][i],Q=inputs[8][i],epsilon=epsilon,lambdai=inputs[6][i],taui=inputs[7][i],f0=f0,
                performance_check=performance_check,ab2_check=ab2_check,
                cm_sep_check=cm_sep_check,
                bin_sep_check=bin_sep_check,rmin_check=rmin_check,
                binding_check=binding_check,
                rt_check=rt_check,rt0_check=rt0_check,abmax_check=abmax_check)
    return data

def multipassages(n_passages,phiis,betai,ebi,eci,omegai,inci,Omegai,q=1/3,Q=4e6,epsilon=0.01,lambdai=1,taui=1,f0=None,showprogress=True): # could add checks back in
    n_systems=phiis.size
    data=passages(phiis,betai,ebi,eci,omegai,inci,Omegai,q=q,Q=Q,epsilon=epsilon,lambdai=lambdai,taui=taui,f0=f0,showprogress=showprogress)
    data.add_column(data['betai'],name='beta0')
    data.add_column(data['ebi'],name='eb0')
    data.add_column(data['inci'],name='inc0')
    data.add_column(np.zeros(n_systems),name='passage')
    data.add_column(np.ones(n_systems),name='weight')
    data.add_column(np.arange(n_systems),name='index0')
    for i in range(0,n_passages-1):
        cs=np.flatnonzero((data['bound']==1) & (data['e1']<1) & (data['passage']==i))    
        n_return=int(n_systems/cs.size)
        print(n_return,' sims per comeback')
        phis=2*np.pi*np.random.rand(n_return*cs.size)
        betas=np.repeat(data['betaf'][cs],n_return)
        ebs=np.repeat(data['e2'][cs],n_return)
        ecs=np.repeat(data['e1'][cs],n_return)
        omegas=np.repeat(data['omega2'][cs],n_return)
        Omegas=np.repeat(data['Omega2'][cs],n_return)
        incs=np.repeat(data['inc2'][cs],n_return)
        lambdas=np.repeat(data['lambdaf'][cs],n_return)
        taus=np.repeat(data['tauf'][cs],n_return)
        
        newdata=passages(phis,betas,ebs,ecs,omegas,incs,Omegas,lambdai=lambdas,taui=taus,f0=f0,q=q,Q=Q,showprogress=showprogress)
        
        newdata.add_column(np.repeat(data['beta0'][cs],n_return),name='beta0')
        newdata.add_column(np.repeat(data['eb0'][cs],n_return),name='eb0')
        newdata.add_column(np.repeat(data['inc0'][cs],n_return),name='inc0')
        newdata.add_column((i+1)*np.ones(n_return*cs.size),name='passage')
        newdata.add_column(np.repeat(data['weight'][cs],n_return)/n_return,name='weight')
        newdata.add_column(np.repeat(data['index0'][cs],n_return),name='index0')
        data=astropy.table.vstack([data,newdata])
    return data

def first_passage(beta,N=1000,q=1/3,Q=4e6,epsilon=0.01,dirname='rundata',savedata=True,indexes=True):
    if (os.path.isdir(dirname)==False) & (savedata==True):
        os.mkdir(dirname)

    #phiis=2*np.pi*np.random.rand(N)
    phiis=2 * np.pi * (np.random.rand(N) - 0.5)
    betais=beta*np.ones(N)
    ebis=np.zeros(N) # Z - can easily allow for more elaborate choice of eb and ec here
    ecis=np.ones(N)
    omegais=2*np.pi*np.random.rand(N)
    Omegais=2*np.pi*np.random.rand(N)
    incis=np.arccos(-1.+2*np.random.rand(N))

    lambdais=np.ones(N)
    tauis=np.ones(N)
    data=passages(phiis,betais,ebis,ecis,omegais,incis,Omegais,q=q,Q=Q,epsilon=epsilon,lambdai=lambdais,taui=tauis)
    if indexes==True:
        data.add_column(range(N),name='i1')
    if savedata==True:
        data.write(dirname+'/beta'+('%.2f' % beta)+'_p1.csv',overwrite=True)
    return data

def next_passage(beta,Npassage,N=1000,q=1/3,Q=4e6,epsilon=0.01,dirname='rundata',savedata=True,prevdata=-1,indexes=True):
    if prevdata==-1:
        pdata=astropy.table.Table.read(dirname+'/beta'+('%.2f' % beta)+'_p'+str(int(Npassage-1))+'.csv')
    cs=np.flatnonzero((pdata['bound']==1) & (pdata['e1']<1))
    Nper=int(np.ceil(N/cs.size))
    print(cs.size,' comebacks, ',Nper,' runs each')
    for i in tqdm(range(cs.size)):
        phiis=2*np.pi*np.random.rand(Nper)
        rp=pdata['a1'][cs[i]]*(1-pdata['e1'][cs[i]])
        rt=pdata['a2'][cs[i]]*(pdata['Q'][cs[i]]**(1/3))
        data=passages(phiis,rt/rp,pdata['e2'][cs[i]],pdata['e1'][cs[i]],\
            pdata['omega2'][cs[i]],pdata['inc2'][cs[i]],pdata['Omega2'][cs[i]],\
            q=q,Q=Q,epsilon=epsilon,lambdai=pdata['lambdaf'][cs[i]],taui=pdata['tauf'][cs[i]],showprogress=False)
        if indexes==True:
            for n in range(1,Npassage):
                data.add_column(pdata['i'+str(int(n))][cs[i]]*np.ones(Nper).astype(int),name='i'+str(int(n)))
            data.add_column(range(Nper),name='i'+str(int(Npassage)))
        if i==0:
            alldata=data
        else:
            alldata=astropy.table.vstack([alldata,data])
    if cs.size>0:
        if savedata==True:
            alldata.write(dirname+'/beta'+('%.2f' % beta)+'_p'+str(int(Npassage))+'.csv',overwrite=True)
        return alldata
    else:
        return -1
