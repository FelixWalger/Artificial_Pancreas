import numpy as np
#from simglucose.analysis.risk import risk_index, magni_risk_index

"""
Collection of Reward Function

possible parameter are:
- bg_hist 
- cgm_hist
- insulin_hist
- risk_hist
and additional
- reward_fun_parameter


Question to think about: the reward should begiven for the cgm measurement
"""



######## Default Rewards: Clarke #####################

def reward_risk(risk_hist, **kwargs):
    """
    reward given the risk history (Clarke, Kovatchev)
    :return: negation of last states risk value
    """
    return -risk_hist[-1]

def clarke_reward_cgm(cgm_hist, **kwargs):
    """
    reward given the cgm history (Clarke, Kovatchev)
    :return: negation of last states risk value
    """
    cgm = cgm_hist[-1]
    fCGM = 1.509 * (np.log(cgm) ** 1.084 - 5.381)
    risk = 10 * (fCGM) ** 2
    return -1 * risk

def clarke_reward_bg(bg_hist, **kwargs):
    """
    reward given the bg history (Clarke, Kovatchev)
    :return: negation of last states risk value
    """
    bg = bg_hist[-1]
    fBG = 1.509 * (np.log(bg) ** 1.084 - 5.381)
    risk = 10 * (fBG) ** 2
    return -1 * risk


### not always negative

def clarke_reward_cgm_positive7(cgm_hist, **kwargs):
    """
    reward given the cgm history (Clarke, Kovatchev)
    :return: negation of last states risk value
    """
    cgm = cgm_hist[-1]
    fCGM = 1.509 * (np.log(cgm) ** 1.084 - 5.381)
    risk = 10 * (fCGM) ** 2
    return -1 * risk + 7

##################### Extra Penalty for low values ####################

def clarke_reward_with_hypo_penalty60_at50(cgm_hist, **kwargs):
    """
    reward inspired by Hettiarachchi et al in G2P2C

    """
    if cgm_hist[-1] < 50:                       # eigentlich müsste cgm_hist nie unter 40 sein, insofern ist das hier default clarke_cgm, deshalb zu 50 geändert
        return -60
    else:
        cgm=cgm_hist[-1]
        fCGM = 1.509 * (np.log(cgm)**1.084 - 5.381)
        risk = 10 * (fCGM)**2
        return -1*risk

def clarke_reward_penalty70and50(cgm_hist, **kwargs):
    """
    new reward function

    extra penalty for <70
    and for <50

    """
    cgm=cgm_hist[-1]
    fCGM = 1.509 * (np.log(cgm)**1.084 - 5.381)
    risk = 10 * (fCGM)**2

    if cgm<50:
        return -1*risk-40
    elif cgm<70:
        return -1*risk-10
    else:
        return -1*risk


def clarke_reward_extra_penalty(cgm_hist, **kwargs):
    """
    new reward function

    extra penalty for <70
    and for <45

    """
    cgm=cgm_hist[-1]
    fCGM = 1.509 * (np.log(cgm)**1.084 - 5.381)
    risk = 10 * (fCGM)**2

    if cgm<45:
        return -1*risk-30
    elif cgm<70:
        return -1*risk-5
    else:
        return -1*risk


######## Magni and Clarke #####################
def clarke_magni_reward_cgm(cgm_hist, **kwargs):
    """
    calculate magni reward of the last observed state given the cgm history
    """
    cgm = max(1, cgm_hist[-1])
    fCGM1 = 3.5506*(np.log(cgm)**.8353-3.7932)
    magni_risk = 10 * (fCGM1)**2

    fCGM2 = 1.509 * (np.log(cgm) ** 1.084 - 5.381)
    clarke_risk = 10 * (fCGM2) ** 2

    return -0.4 * magni_risk - 0.6 * clarke_risk



######## Default Rewards: Magni #####################

def magni_reward_bg(bg_hist, **kwargs):
    """
    calculate the real magni reward of the last state given the bg history
    """
    bg = max(1, bg_hist[-1])
    fBG = 3.5506*(np.log(bg)**.8353-3.7932)
    risk = 10 * (fBG)**2
    return -1*risk


def magni_reward_cgm(cgm_hist, **kwargs):
    """
    calculate magni reward of the last observed state given the cgm history
    """
    cgm = max(1, cgm_hist[-1])
    fBG = 3.5506*(np.log(cgm)**.8353-3.7932)
    risk = 10 * (fBG)**2
    return -1*risk


def magni_single_reward(bg_reading):
    """
    calculate magni risk (positiv!) given one bg reading
    """
    bg = max(1, bg_reading)
    fBG = 3.5506*(np.log(bg)**.8353-3.7932)
    risk = 10 * (fBG)**2
    return risk



############### Dynamic rewards ###################

def dynamic_reward(cgm_hist, reward_fun_parameter, **kwargs):
    """

    """
    eta = reward_fun_parameter
    sigma = 1/len(cgm_hist)
    r_t = magni_single_reward(cgm_hist[-1])  #risk
    r_t_1 = magni_single_reward(cgm_hist[-2])

    r_t_p = r_t + sigma
    r_t_1_p = r_t_1 + sigma

    ro = (r_t_p-r_t_1_p)/min(abs(r_t_p), abs(r_t_1_p))
    lambda_var = np.sign(r_t - r_t_1)
    x = ro + lambda_var

    if x > eta or x < -eta:
        risk = r_t_p + (np.arctan(x*np.pi/2*1/eta)-lambda_var)*abs(r_t_p)
    else:
        risk = r_t

    return -1*risk

def dynamic_reward_delay6(cgm_hist, reward_fun_parameter, **kwargs):

    eta = reward_fun_parameter
    sigma = 1/len(cgm_hist)
    r_t = magni_single_reward(cgm_hist[-1])
    r_t_1 = magni_single_reward(cgm_hist[-6])

    r_t_p = r_t + sigma
    r_t_1_p = r_t_1 + sigma

    ro = (r_t_p-r_t_1_p)/min(abs(r_t_p), abs(r_t_1_p))
    lambda_var = np.sign(r_t - r_t_1)
    x = ro + lambda_var

    if x > eta or x < -eta:
        risk = r_t_p + (np.arctan(x*np.pi/2*1/eta)-lambda_var)*abs(r_t_p)
    else:
        risk = r_t

    return -1*risk

def dynamic_reward_delay6(cgm_hist, reward_fun_parameter, **kwargs):

    eta = reward_fun_parameter
    sigma = 1/len(cgm_hist)
    r_t = magni_single_reward(cgm_hist[-1])
    r_t_1 = magni_single_reward(cgm_hist[-6])

    r_t_p = r_t + sigma
    r_t_1_p = r_t_1 + sigma

    ro = (r_t_p-r_t_1_p)/min(abs(r_t_p), abs(r_t_1_p))
    lambda_var = np.sign(r_t - r_t_1)
    x = ro + lambda_var

    if x > eta or x < -eta:
        risk = r_t_p + (np.arctan(x*np.pi/2*1/eta)-lambda_var)*abs(r_t_p)
    else:
        risk = r_t

    return -1*risk

def dynamic_reward_delay678_avg(cgm_hist, reward_fun_parameter, **kwargs):

    eta = reward_fun_parameter
    sigma = 1/len(cgm_hist)
    r_t = magni_single_reward(cgm_hist[-1])
    r_t_1 = magni_single_reward((cgm_hist[-6]+cgm_hist[-7]+cgm_hist[-8])/3)

    r_t_p = r_t + sigma
    r_t_1_p = r_t_1 + sigma

    ro = (r_t_p-r_t_1_p)/min(abs(r_t_p), abs(r_t_1_p))
    lambda_var = np.sign(r_t - r_t_1)
    x = ro + lambda_var

    if x > eta or x < -eta:
        risk = r_t_p + (np.arctan(x*np.pi/2*1/eta)-lambda_var)*abs(r_t_p)
    else:
        risk = r_t

    return -1*risk


def average_future_reward(cgm_hist, reward_fun_parameter, **kwargs):

    pred_horizon = reward_fun_parameter
    if 'alpha' in kwargs.keys():
        alpha = kwargs['alpha']
    else:
        alpha = 1
    cgm = max(1, cgm_hist[-(pred_horizon+1)])
    fbg = 3.5506*(np.log(cgm)**.8353-3.7932)
    risk = 10 * fbg**2

    cgm_pred = [max(1, cgm_hist[-(1+i)]) for i in range(pred_horizon)]
    fbg_pred = [3.5506*(np.log(cgm_i)**.8353-3.7932) for cgm_i in cgm_pred]
    risk_pred = [10 * fbg_i**2 for fbg_i in fbg_pred]

    full_risk = risk + alpha*np.mean(risk_pred)

    return -1*full_risk
