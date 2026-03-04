'''
CLARKE ERROR GRID ANALYSIS      ClarkeErrorGridPlotly.py
Need plotly.graph_objects
The Clarke Error Grid shows the differences between a blood glucose predictive measurement and a reference measurement,
and it shows the clinical significance of the differences between these values.
The x-axis corresponds to the reference value and the y-axis corresponds to the prediction.
The diagonal line shows the prediction value is the exact same as the reference value.
This grid is split into five zones. Zone A is defined as clinical accuracy while
zones C, D, and E are considered clinical error.
Zone A: Clinically Accurate
    This zone holds the values that differ from the reference values no more than 20 percent
    or the values in the hypoglycemic range (<70 mg/dl).
    According to the literature, values in zone A are considered clinically accurate.
    These values would lead to clinically correct treatment decisions.
Zone B: Clinically Acceptable
    This zone holds values that differe more than 20 percent but would lead to
    benign or no treatment based on assumptions.
Zone C: Overcorrecting
    This zone leads to overcorrecting acceptable BG levels.
Zone D: Failure to Detect
    This zone leads to failure to detect and treat errors in BG levels.
    The actual BG levels are outside of the acceptable levels while the predictions
    lie within the acceptable range
Zone E: Erroneous treatment
    This zone leads to erroneous treatment because prediction values are opposite to
    actual BG levels, and treatment would be opposite to what is recommended.
SYNTAX:
        plot, zone = clarke_error_grid(ref_values, pred_values, title_string)
INPUT:
        ref_values          List of n reference values.
        pred_values         List of n prediciton values.
        title_string        String of the title.
OUTPUT:
        plot                The Clarke Error Grid Plot returned by the function.
                            Use this with plot.show()
        zone                List of values in each zone.
                            0=A, 1=B, 2=C, 3=D, 4=E
EXAMPLE:
        plot, zone = clarke_error_grid(ref_values, pred_values, "00897741 Linear Regression")
        plot.show()
References:
[1]     Clarke, WL. (2005). "The Original Clarke Error Grid Analysis (EGA)."
        Diabetes Technology and Therapeutics 7(5), pp. 776-779.
[2]     Maran, A. et al. (2002). "Continuous Subcutaneous Glucose Monitoring in Diabetic
        Patients" Diabetes Care, 25(2).
[3]     Kovatchev, B.P. et al. (2004). "Evaluating the Accuracy of Continuous Glucose-
        Monitoring Sensors" Diabetes Care, 27(8).
[4]     Guevara, E. and Gonzalez, F. J. (2008). Prediction of Glucose Concentration by
        Impedance Phase Measurements, in MEDICAL PHYSICS: Tenth Mexican
        Symposium on Medical Physics, Mexico City, Mexico, vol. 1032, pp.
        259261.
[5]     Guevara, E. and Gonzalez, F. J. (2010). Joint optical-electrical technique for
        noninvasive glucose monitoring, REVISTA MEXICANA DE FISICA, vol. 56,
        no. 5, pp. 430434.
Made by:
Maciej Combrzynski-Nogala
19/08/22

Based on the Matlab Clarke Error Grid Analysis File Version 1.2 by:
Edgar Guevara Codina
codina@REMOVETHIScactus.iico.uaslp.mx
March 29 2013

And on the implementation of the Clarke Error Grid Analysis in matplotlib by:
Trevor Tsue
https://github.com/suetAndTie/ClarkeErrorGrid
July 18 2017
'''

import plotly.graph_objects as go


#This function takes in the reference values and the prediction values as lists and returns a list with each index corresponding to the total number
#of points within that zone (0=A, 1=B, 2=C, 3=D, 4=E) and the plot
def clarke_error_grid(ref_values, pred_values, title_string=""):

    #Checking to see if the lengths of the reference and prediction arrays are the same
    assert (len(ref_values) == len(pred_values)), "Unequal number of values (reference : {}) (prediction : {}).".format(len(ref_values), len(pred_values))

    #Checks to see if the values are within the normal physiological range, otherwise it gives a warning
    #if max(ref_values) > 400 or max(pred_values) > 400:
    #    print("Input Warning: the maximum reference value {} or the maximum prediction value {} exceeds the normal physiological range of glucose (<400 mg/dl).".format(max(ref_values), max(pred_values)))
    #if min(ref_values) < 0 or min(pred_values) < 0:
    #    print("Input Warning: the minimum reference value {} or the minimum prediction value {} is less than 0 mg/dl.".format(min(ref_values),  min(pred_values)))

    #Clear plot
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(x=ref_values, y=pred_values, mode="markers", line=dict(color='#ee000d'),
                     marker=dict(size=4), hoverinfo='skip'))
    fig.update_layout(
        title={
            'text': title_string,
            'y': 0.9,
            'x': 0.5,
            'xanchor': 'center',
            'yanchor': 'top', },
        autosize=False,
        width=850,
        height=800,
        showlegend=False,
        template='simple_white',
        xaxis=dict(
            title="Reference Concentration (mg/dl)",
            range=[0, 400],
            tickmode='array',
            tickvals=[0, 50, 100, 150, 200, 250, 300, 350, 400]
        ),
        yaxis=dict(
            title="Prediction Concentration (mg/dl)",
            range=[0, 400],
            tickmode='array',
            tickvals=[0, 50, 100, 150, 200, 250, 300, 350, 400]
        ),
    )
    fig.add_trace(
        go.Scatter(x=[0, 400], y=[0, 400], line=dict(color='black', width=1, dash='dash'), marker=dict(opacity=0),
                   hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=[0, 175 / 3, None,
                                175 / 3, 400 / 1.2, None,
                                70, 70, None,
                                0, 70, None,
                                70, 290, None,
                                70, 70, None,
                                70, 400, None,
                                180, 180, None,
                                180, 400, None,
                                240, 240, None,
                                240, 400, None,
                                130, 180, None,
                                ],
                             y=[70, 70, None,
                                70, 400, None,
                                84, 400, None,
                                180, 180, None,
                                180, 400, None,
                                0, 56, None,
                                56, 320, None,
                                0, 70, None,
                                70, 70, None,
                                70, 180, None,
                                180, 180, None,
                                0, 70, None,
                                ],
                             line=dict(color='#a08bd4', width=1, dash='solid'),
                             marker=dict(opacity=0),
                             hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=[
                                0.02, 0.02, None,
                                0, 130, None,
                                0, 175 / 3, None,
                                175 / 3, 70, None,
                                70, 70, None,                                
                                70, 290, None,
                                180, 240, None,
                                240, 240, None,
                                240, 400, None,
                                130, 180, None,
                                290, 400, None,
                                399.98, 399.98, None
                                ],
                             y=[
                                0, 70, None,
                                0.02, 0.02, None,
                                70, 70, None,
                                70, 84, None,
                                84, 180, None,                          
                                180, 400, None,
                                70, 70, None,
                                70, 180, None,
                                180, 180, None,
                                0, 70, None,
                                399.98, 399.98, None,
                                180, 400, None
                                ],
                             line=dict(color='black', width=3, dash='solid'),
                             marker=dict(opacity=0),
                             hoverinfo='skip'
                             ))
    
    #coloring frame
    fig.add_trace(go.Scatter(x=[
                                400, 400, None,
                                400, 0, None
                                ],
                             y=[
                                0, 400, None,
                                400, 400, None
                                ],
                             line=dict(color='black', width=2, dash='solid'),
                             marker=dict(opacity=0),
                             hoverinfo='skip'
                             ))
    
    
    # Add zone titles
    fig.add_trace(go.Scatter(
        x=[340, 45, 350, 150, 120, 165, 30, 350, 30, 350],
        y=[360, 15, 225, 220, 310, 15, 120, 120, 275, 15],
        mode="markers+text",
        marker=dict(opacity=0),        
        text=["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"],
        textposition="top center",
        textfont=dict(
            color="#305cc2",
            size=20
            ),
        hoverinfo='skip'
    ))

    #Statistics from the data
    zone = [0] * 5
    for i in range(len(ref_values)):
        if (ref_values[i] <= 70 and pred_values[i] <= 70) or (pred_values[i] <= 1.2*ref_values[i] and pred_values[i] >= 0.8*ref_values[i]):
            zone[0] += 1    #Zone A

        elif (ref_values[i] >= 180 and pred_values[i] <= 70) or (ref_values[i] <= 70 and pred_values[i] >= 180):
            zone[4] += 1    #Zone E

        elif ((ref_values[i] >= 70 and ref_values[i] <= 290) and pred_values[i] >= ref_values[i] + 110) or ((ref_values[i] >= 130 and ref_values[i] <= 180) and (pred_values[i] <= (7/5)*ref_values[i] - 182)):
            zone[2] += 1    #Zone C
        elif (ref_values[i] >= 240 and (pred_values[i] >= 70 and pred_values[i] <= 180)) or (ref_values[i] <= 175/3 and pred_values[i] <= 180 and pred_values[i] >= 70) or ((ref_values[i] >= 175/3 and ref_values[i] <= 70) and pred_values[i] >= (6/5)*ref_values[i]):
            zone[3] += 1    #Zone D
        else:
            zone[1] += 1    #Zone B

    zones = [i / len(ref_values) for i in zone]

    return fig, zones
