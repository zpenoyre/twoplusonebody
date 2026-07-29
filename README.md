# twoplusonebody
simulates 2+1 body gravitational interactions

any three body interaction can be reduced down to (1 of 3 combinations of) inner and outer binary - we choose the inner as the one with the shortest period (/lowest dynamical time if all unbound) and the orbit of the outer is expressed relative to the center of mass of the inner - this code is tailored directly to hyperbolic encounters between a binary and a third object, but could be used for any 3 body system - integration performed via rebound

integration starts kbegin(=5) inner periods before (nominal) outer periapse, and runs until the outer is unbound (and far away), or the outer period is greater than kend(=10) inner periods, or inttimemax(=10) seconds of integration time have elapsed - this allows for multiple interactions in one simulation

the outermost body (the 'third') is calculated at each timestep, and can change multiple times over one simulation

    run=runsim(Q,q,beta,ec,Omc,ic,omc,ab,eb,Omb,ib,omb,phase,
    m=1,G=G_default,kbegin=5,kend=10,recordpos=False,showplots=False,inttimemax=10)

Q is the mass ratio of the outer to the inner binary (>>1 for hills mechanism, <<1 for binary SMBH), and q is the mass ratio of the members of the inner binary
beta is the diving factor (see e.g. Sersante+ 2025)
c refers to the outer binary and b to the inner binary
e, Om, i and om are all typical orbital elements
phase is the inner binary phase at integration start (t=0)
m and G just set the units (default AU, yr and Msun)
showplots is an optional flag to show the evolution (requires my other module, zplots, currently)

the data is returned in an astropy table recording the state at each timestep

helper functions include:
full_state() can be used to get back the positions of all 3 masses at each time
state_to_elements() which converts the positions and velocities of two bodies to orbital elements
elements_to_state() which converts orbital elements to the positions and velocities of two bodies
