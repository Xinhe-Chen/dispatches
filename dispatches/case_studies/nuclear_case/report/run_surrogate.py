import os
import json
import numpy as np
from pyomo.common.fileutils import this_file_dir
from tensorflow import keras

# path for folder that has surrogate models
surrogate_dir = os.path.join(this_file_dir(), "nn_steady_state")

with open(os.path.join(surrogate_dir, "revenue_input_output_scaling_data.json"), 'rb') as f:
    revenue_data = json.load(f)

input_bounds_revenue = {
    i: (revenue_data['xmin'][i], revenue_data['xmax'][i]) 
    for i in range(len(revenue_data['xmin']))
}

# ================ Get input-output scaling factors for revenue ====================================
nn_revenue = keras.models.load_model(os.path.join(surrogate_dir, "keras_revenue"))

# Predict the base case revenue
input_data_origin = np.array([0,0,15,500])
input_data_scaled = (input_data_origin - np.array(revenue_data['xm_inputs']))/np.array(revenue_data['xstd_inputs'])
print(input_data_scaled)
y_scaled = nn_revenue.predict(np.array([input_data_scaled]))[0]

y_unscaled = y_scaled * np.array(revenue_data['y_std']) + np.array(revenue_data['y_mean'])

print(y_unscaled)