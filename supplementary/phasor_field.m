% Reconstruction code for the "Phasor Fields: Virtual Wave Optics for
% Non-Line-of-Sight Imaging" paper, which allows to generate the scenes
% presented in the paper.
%
% The accompanying mat files contain the raw data from the CNLOS captures.
%

%% looping save in folder figure save
%这里的五个场景都是2018年LCT中的数据
scene=2;

bin_resolution = 4e-12; 
c              = 3e8;   

isbackprop = 0;         
isdiffuse  = 0;         
K          = 2;         
snr        = 8e-1;      

trivial_snr_parameter = 0.01; 

z_trim     = 600;      

switch scene
    case {1}
        load ../data/data_mannequin.mat
        z_offset = 300;
        s_lamda_limit = 100 * 0.7/63;
        %s_lamda_limit使用的虚拟波的波长极限，更好的写法是：
        %delta_p=2*width/(size(rect_data,1)-1);%墙上的采样距离，横纵的总距离为2*width
        %s_lamda_limit=delta_p;%虚拟波的波长极限,单位是米
        %s_lamda_limit=s_lamda_limit*100;%将单位变成厘米
        sampling_coeff = 2;%取2刚好满足采样定理的最小值
        %之后的虚拟波长这样给出
        %VirtualWaveLength = sampling_coeff * (s_lamda_limit * 2);
        %sampling_coeff只要大于2就好了

    case {2}
        load ../data/data_exit_sign.mat
        z_offset = 600;
        s_lamda_limit = 100 * 0.8/63;
        sampling_coeff = 3;
    case {3}
        load ../data/data_s_u.mat
        z_offset = 800;
        s_lamda_limit = 100 * 0.7/63;
        sampling_coeff = 3;
    case {4}
        load ../data/data_outdoor_s.mat
        z_offset = 700;
        s_lamda_limit = 100 * 1.0/31;
        sampling_coeff = 2;
    case {5}
        load ../data/data_diffuse_s.mat
        z_offset = 100;
        s_lamda_limit = 100 * 0.7/63;
        sampling_coeff = 5;

        isdiffuse = 1;
        snr = snr.*1e-1;
end

N = size(rect_data,1);       
M = size(rect_data,3);        
range = M.*c.*bin_resolution; 

M=512;

z_trim=600;

psf = definePsf(N,M,width./range);
fpsf = fftn(psf);
if (~isbackprop)
    invpsf = conj(fpsf) ./ (abs(fpsf).^2 + 1./snr);      
else
    invpsf = conj(fpsf);
end
bp_invpsf = conj(fpsf);
[mtx,mtxi] = resamplingOperator(M);

data = permute(rect_data(:,:,z_trim+1:z_trim+M),[3 2 1]);

grid_z = repmat(linspace(0,1,M)',[1 N N]);

tic;
if (isdiffuse)
    data = data.*(grid_z.^4);
else
    data = data.*(grid_z.^2);
end

tdata = zeros(2.*M,2.*N,2.*N);
tdata(1:end./2,1:end./2,1:end./2)  = reshape(mtx*data(:,:),[M N N]);
%到这里为止都是LCT一样的代码
test0=squeeze(tdata(3,:,2));

%%%phasor field的三行代码
VirtualWaveLength = sampling_coeff * (s_lamda_limit * 2);
virtualtemporalenvelop = 80; % define temporal wave length, unit index
[phasor_tdata_cos, phasor_tdata_sin] = waveconvolution(bin_resolution, virtualtemporalenvelop, VirtualWaveLength, tdata);

test1=squeeze(phasor_tdata_cos(:,2,3));

%LCT
tvol = ifftn(fftn(tdata).*invpsf);
tvol = tvol(1:end./2,1:end./2,1:end./2);

%FBP
tvol_bp = ifftn(fftn(tdata).*bp_invpsf);
tvol_bp = tvol_bp(1:end./2,1:end./2,1:end./2);

%phasor field
tvol_phasorbp_sin = ifftn(fftn(phasor_tdata_sin).*bp_invpsf);
tvol_phasorbp_sin = tvol_phasorbp_sin(1:end./2,1:end./2,1:end./2);
phasor_tdata_cos = ifftn(fftn(phasor_tdata_cos).*bp_invpsf);       
phasor_tdata_cos = phasor_tdata_cos(1:end./2,1:end./2,1:end./2);
tvol_phasor = sqrt(tvol_phasorbp_sin.^2 + phasor_tdata_cos.^2);

vol  = reshape(mtxi*tvol(:,:),[M N N]);
vol  = max(real(vol),0);                        

vol_phasor  = reshape(mtxi*tvol_phasor(:,:),[M N N]);
vol_phasor  = max(real(vol_phasor),0); 

test4=squeeze(vol_phasor(1,:,1))';

toc;

tic_z = linspace(0,range./2,size(vol,1));
tic_y = linspace(-width,width,size(vol,2));
tic_x = linspace(-width,width,size(vol,3));

ind = round(M.*2.*width./(range./2));
vol = vol(:,:,end:-1:1);
vol = vol((1:ind)+z_offset,:,:);

vol_phasor = vol_phasor(:,:,end:-1:1);
vol_phasor = vol_phasor((1:ind)+z_offset,:,:);

tic_z = tic_z((1:ind)+z_offset);

H = NLOSfilter('log',[5 5 5]);
filter_result = convn(tvol_bp,H,'valid');
filter_result = abs(filter_result);

filter_result = (filter_result - min(filter_result(:)))/(max(filter_result(:)) - min(filter_result(:)));

fbp_method  = max(real(filter_result),0);

%U是空间采样点数目横向的大小，V是时间采样点数目
% 这里定义的是三维卷积核，x^2+y^2+z^2=(t^2c^2)/4
function psf = definePsf(U,V,slope)
% Local function to computeD NLOS blur kernel
% 划分空间网格
x = linspace(-1,1,2.*U);
y = linspace(-1,1,2.*U);
z = linspace(0,2,2.*V);%Z方向的距离为2m
[grid_z,grid_y,grid_x] = ndgrid(z,y,x);

% Define PSF
psf = abs(((4.*slope).^2).*(grid_x.^2 + grid_y.^2) - grid_z);
% min(psf,[],1)表示返回1*2U*2U的张量，计算出时间上的最小值
% repeat(A,[2.*V 1 1])指A的一维扩充到2V个，然后其他维度保持不变
% ==返回一个逻辑数组，然后转成double类型
%找到最接近于0的时间作为δ函数取到的点，对于每个psf(:,i,j)，都只有一个时刻为1
psf = double(psf == repmat(min(psf,[],1),[2.*V 1 1]));
psf = psf./sum(psf(:,U,U));%sum(psf(:,U,U))=1，所以并不太需要在这里进行归一化
psf = psf./norm(psf(:));%norm(psf(:))=U*U，也就是点的数目
psf = circshift(psf,[0 U U]);%每个维度循环地移动，也就是x=(x+0)%xlen;y=(y+U)%ylen;z=(z+U)%zlen
%最后这一步应该是为了适配matlab的fftn，所以做了一个平移
end

% 第一个是Rt,第二个是Rz^{-1}，理论上大小都是M^2*M，M^2行里面都只有M行有数值，所以是稀疏矩阵
% Rt将原本的τ(x,y,t)变成v^(3/2)τ(x,y,v)
% Rz^{-1}将1/2\sqrt(u)\rho(x,y,sqrt(u))映射到\rho(x,y,z)
% 但是这个代码做了大幅优化，既然只有M行是有效，不如直接压缩成M*M，于是返回的两个矩阵都是M*M
% 不过这要求M必须是2的整数倍
% 但是Rt和Rz^{-1}应该很不一样，但是因为原始信号在第一步乘上了v^2，导致v^(3/2)τ(x,y,v)变成了1/\sqrt(v)τ(x,y,v)
% 这样使得两个矩阵变得有着惊人的相似了
% 成像本来是(x,y,z)->(x',y',t)的映射，这里的重采样算子变成了(x,y,u)->(x',y',v)的映射
function [mtx,mtxi] = resamplingOperator(M)
% Local function that defines resampling operators

%S=sparse(i,j,s,m,n,num) 由向量i,j,s生成一个m*n的含有num个非零元素的稀疏矩阵S
mtx = sparse([],[],[],M.^2,M,M.^2);%M^2*M的全零稀疏矩阵

x = 1:M.^2;
%sub2ind是给出mtx矩阵的大小(a,b)，给出行列索引(i,j)，返回对应的索引值，本质上就是i*b+j
mtx(sub2ind(size(mtx),x,ceil(sqrt(x)))) = 1;%访问mtx的(x,ceil(sqrt(x)))的元素
%A = spdiags(B,d,m,n)产生一个m*n的稀疏矩阵根据B的每一列，并将其他位置填上d
%这里就是得到主对角线元素为1./sqrt(x)'的M^2*M^2的稀疏矩阵
mtx  = spdiags(1./sqrt(x)',0,M.^2,M.^2)*mtx;%mtx的每一行除以sqrt(x)
mtxi = mtx';

% 对M^2*M的矩阵压缩到M*M
K = log(M)./log(2);%计算log2(M)
for k = 1:round(K)
    mtx  = 0.5.*(mtx(1:2:end,:)  + mtx(2:2:end,:));%相邻两行取平均合并
    mtxi = 0.5.*(mtxi(:,1:2:end) + mtxi(:,2:2:end));
end
end

function [real, img] = waveconvolution(time_resolution, virtual_guassian_size, virtual_lamda, data_t)
% Input parameter: 
% time_resolution:  unit second, time resolution per time bin 
% virtual_guassian_size:   integer, represent as virtual phasor wave guassian envelop
% virtual_lamda:     unit cm, virtual phasor wavelength
% data_t:               3D temporal measurement

% Output parameter:
% real, img: real and imaginary part of the virtual phasor wave

    c = 299792458; % speed of light
    s_z = time_resolution * c * 100; % unit: cm

    Sinusoid_pattern = virtual_guassian_size * s_z / virtual_lamda;

    Gauss_sigma = 0.3;

    sin_wave = sin(2*pi*(Sinusoid_pattern * linspace(1,virtual_guassian_size,virtual_guassian_size)')/virtual_guassian_size);
    cos_wave = cos(2*pi*(Sinusoid_pattern * linspace(1,virtual_guassian_size,virtual_guassian_size)')/virtual_guassian_size);
    gauss_wave = gausswin(virtual_guassian_size, 1/Gauss_sigma);

    Virtual_Wave_sin = sin_wave .* gauss_wave;
    Virtual_Wave_cos = cos_wave .* gauss_wave;
    %w=2pif=2c pi/lambda, t=time_resolution*[1 2 3 4 ...]
    % 上面这一段做的事情是计算e^{iwt}e^{(t-t0)^2/sigma^2}，这是共轴非视域phasor field的发射复振幅。
    % 但是复数的计算很麻烦，为了算的快，可以分成两项来算：正弦项和余弦项，分别重采样...
    % 采样数目为virtual_guassian_size
    % 下面再进行卷积，就可以得到P(x_c,t)

    for laser_index = 1 : size(data_t,2)
        for camera_index = 1 : size(data_t,3)
            time_response = squeeze(data_t(:,laser_index, camera_index));

            % Wave convolution
            real(:,laser_index, camera_index) = conv(time_response,Virtual_Wave_sin, 'same');
            img(:,laser_index, camera_index) = conv(time_response,Virtual_Wave_cos, 'same');

        end
    end 

end
