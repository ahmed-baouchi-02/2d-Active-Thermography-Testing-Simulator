import air_properties as air

def Conv_UP_Surf(Tc, Tin, L):
    Pr = air.viscosity(Tc)[0] * air.CpCv(Tc)[0] / air.conductiviy(Tc)
    Gr = 9.81 * abs(Tc-Tin) * (L**3)/ ((air.viscosity(Tc)[1]**2) * (Tc+273.15))
    if Pr*Gr <= 8.e6 :
        Nu = 0.54*((Pr*Gr)**0.25)
        h = Nu * air.conductiviy(Tc)
        q =  h * (Tc-Tin)
    else:
        Nu = 0.15*((Pr*Gr)**0.33)
        h = Nu * air.conductiviy(Tc)
        q =  h * (Tc-Tin)
    return q

def Conv_LOW_Surf(Tc, Tin, L):
    Pr = air.viscosity(Tc)[0] * air.CpCv(Tc)[0] / air.conductiviy(Tc)
    Gr = 9.81 * abs(Tc-Tin) * (L**3)/ ((air.viscosity(Tc)[1]**2) * (Tc+273.15))
    Nu = 0.27*((Pr*Gr)**0.25)
    h = Nu * air.conductiviy(Tc)
    q =  h * (Tc-Tin)
    return q
