%用于检验Matcuda结果是否正确的matlab代码
load("../data/data_resolution_chart_40cm.mat");

tic;
sig=rect_data;
width=0.2;
% Confocal Non-Light-of-Sight (C-NLOS) reconstruction procedure for paper
% titled "Confocal Non-Line-of-Sight Imaging Based on the Light Cone Transform"
% by Matthew O'Toole, David B. Lindell, and Gordon Wetzstein.
%
% Constants
bin_resolution = 4e-12; % Native bin resolution for SPAD is 4 ps
c              = 3e8;   % Speed of light (meters per second)

% Adjustable parameters
isbackprop = 0;         % Toggle backprojection
isdiffuse  = 0;         % Toggle diffuse reflection
snr        = 8e-1;      % SNR value
% snr = SBR;
z_trim     = 600;       % Set first 600 bins to zero

N = size(sig,1);        % Spatial resolution of data，空间采样点数为N*N
M = size(sig,3);        % Temporal resolution of data,也就是时间维度采样数目
range = M.*c.*bin_resolution; % Maximum range for histogram
M=32;

% Define NLOS blur kernel 
psf = definePsf(N,M,width./range);%1024*128*128

% Compute inverse filter of NLOS blur kernel
fpsf = fftn(psf);
% temp1=squeeze(fpsf(2,1,:));
% if (~isbackprop)
   invpsf = conj(fpsf) ./ (abs(fpsf).^2 + 1./snr);
% else
%     invpsf = conj(fpsf);
% end

% Define transform operators
[mtx,mtxi] = resamplingOperator(M);

% Permute data dimensions
data = permute(sig(:,:,z_trim+1:z_trim+M),[3 2 1]);

% Define volume representing voxel distance from wall
grid_z = repmat(linspace(0,1,M)',[1 N N]);

display('Inverting...');
tic;

% Step 1: Scale radiometric component
data = data.*(grid_z.^2);

% Step 2: Resample time axis and pad result
tdata = zeros(2.*M,2.*N,2.*N);
tdata(1:end./2,1:end./2,1:end./2) = reshape(mtx*data(:,:),[M N N]);%mtx 512*512(也许本来应该是512*512,512大小，因此data的第一维必须要是时间维度)
%data(:,:)表示把最后两个维度拉成一维，原先是512*64*64，data(:,:)变成512*4096

temp1=squeeze(tdata(1,:,1));

% Step 3: Convolve with inverse filter and unpad result
tvol = ifftn(fftn(tdata).*invpsf);
temp2=squeeze(tvol(1,:,1));
tvol = tvol(1:end./2,1:end./2,1:end./2);

% Step 4: Resample depth axis and clamp results
vol  = reshape(mtxi*tvol(:,:),[M N N]);
vol  = max(real(vol),0); %把小于0的数值都设置为0

toc;

temp=squeeze(vol(1,:,1));
display('... done.');
time_elapsed = toc;

display(sprintf(['Reconstructed volume of size %d x %d x %d '...
    'in %f seconds'], size(vol,3),size(vol,2),size(vol,1),time_elapsed));

%width是隐藏空间选择的范围，为-width到width
tic_z = linspace(0,range./2,size(vol,1));
tic_y = linspace(-width,width,size(vol,2));
tic_x = linspace(-width,width,size(vol,3));

% Crop and flip reconstructed volume for visualization
ind = round(M.*2.*width./(range./2));
vol = vol(:,:,end:-1:1);
% vol = vol((1:ind)+z_offset,:,:);
% tic_z = tic_z((1:ind)+z_offset);

% % View result
figure;

subplot(1,3,1);
imagesc(tic_x,tic_y,squeeze(max(vol,[],1)));
title('Front view');
set(gca,'XTick',linspace(min(tic_x),max(tic_x),3));
set(gca,'YTick',linspace(min(tic_y),max(tic_y),3));
set(gca,'YDir','normal');
xlabel('x (m)');
ylabel('y (m)');
colormap('gray');
axis square;

subplot(1,3,2);
imagesc(tic_x,tic_z,squeeze(max(vol,[],2)));
title('Top view');
set(gca,'XTick',linspace(min(tic_x),max(tic_x),3));
set(gca,'YTick',linspace(min(tic_z),max(tic_z),3));
xlabel('x (m)');
ylabel('z (m)');
colormap('gray');
axis square;


subplot(1,3,3);
imagesc(tic_z,tic_y,squeeze(max(vol,[],3))')
title('Side view');
set(gca,'XTick',linspace(min(tic_z),max(tic_z),3));
set(gca,'YTick',linspace(min(tic_y),max(tic_y),3));
xlabel('z (m)');
ylabel('y (m)');
colormap('gray');
axis square;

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

test00=squeeze(psf(:,1,2));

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