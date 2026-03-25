import numpy as np
import scipy.io
files=['data_diffuse_s','data_dot_chart_40cm','data_dot_chart_65cm','data_exit_sign','data_mannequin','data_outdoor_s','data_resolution_chart_40cm','data_resolution_chart_65cm','data_s_u']
for file in files:
    mat=scipy.io.loadmat('{}.mat'.format(file))
    data = mat['rect_data'] #输出类型为uint16
    np.save('{}.npy'.format(file),data)