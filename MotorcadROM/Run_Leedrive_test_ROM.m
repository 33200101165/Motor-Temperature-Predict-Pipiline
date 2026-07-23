%% Run_Leedrive_test_ROM.m
% 运行 Leedrive_test_ROM.slx，导出10个 Outport 信号到 CSV
% 仿真时长 10000s，每秒记录一行数据
%
% 输出信号 (10路 Outport):
%   Out  (Port1):  节点温度组1     Out1 (Port2):  节点温度组2
%   Out2 (Port3):  节点温度组3     Out3 (Port4):  节点温度组4
%   Torque (Port5): 扭矩参考       Speed (Port6): 转速参考
%   HW_flowrate (Port7):  水套流量  HW_temp (Port8):  水套入口温度
%   Vent_flowrate (Port9): 通风流量 Vent_temp (Port10): 通风入口温度

clear; clc; close all;

model_name = 'Leedrive_test_ROM';
csv_path   = 'Leedrive_test_ROM_output.csv';

% ========== 仿真参数 ==========
sim_time       = 16000;   % 仿真总时长 (s)
sample_interval = 5;      % 采样间隔 (s)
time_grid       = (0:sample_interval:sim_time)';   % 2001行 (含 t=0)

fprintf('========================================\n');
fprintf('模型: %s.slx\n', model_name);
fprintf('仿真时长: %d s\n', sim_time);
fprintf('采样间隔: %d s\n', sample_interval);
fprintf('预计数据行数: %d\n', length(time_grid));
fprintf('========================================\n\n');

% ========== 打开模型 ==========
fprintf('打开模型 %s ...\n', model_name);
open_system(model_name);

% 关闭日志以加速仿真
set_param(model_name, 'SignalLogging', 'off');
set_param(model_name, 'DSMLogging', 'off');

% 重置状态加载设置（避免分段仿真残留）
set_param(model_name, 'LoadInitialState', 'off');
set_param(model_name, 'SaveFinalState', 'off');

% ========== 验证 Outport ==========
outport_blocks = find_system(model_name, 'SearchDepth', 1, 'BlockType', 'Outport');
n_ports = length(outport_blocks);
fprintf('找到 %d 个 Outport 模块:\n', n_ports);
for i = 1:n_ports
    port_name = get_param(outport_blocks{i}, 'Name');
    port_num  = get_param(outport_blocks{i}, 'Port');
    fprintf('  %s -> Port %s\n', port_name, port_num);
end

% ========== 运行仿真 ==========
fprintf('\n开始仿真 (StopTime = %d s)...\n', sim_time);
tic;

try
    out = sim(model_name, ...
        'StopTime', num2str(sim_time), ...
        'SaveOutput', 'on', ...
        'OutputSaveName', 'yout');
catch ME
    error('仿真失败: %s', ME.message);
end

elapsed = toc;
fprintf('仿真完成，用时 %.1f 秒\n\n', elapsed);

% ========== 提取数据并写入 CSV ==========
fprintf('提取输出信号并写入 CSV ...\n');

yout = out.yout;
n_signals = 10;  % Out, Out1, Out2, Out3, Torque, Speed, HW_flowrate, HW_temp, Vent_flowrate, Vent_temp
sig_labels = {'Out','Out1','Out2','Out3','Torque','Speed','HW_flowrate','HW_temp','Vent_flowrate','Vent_temp'};

interp_data = cell(1, n_signals);

for k = 1:n_signals
    fprintf('  处理信号: %s ...', sig_labels{k});

    % 获取 timeseries
    if isa(yout, 'Simulink.SimulationData.Dataset')
        elem = yout{k};
        if isa(elem.Values, 'timeseries')
            ts = elem.Values;
        elseif isa(elem.Values, 'timetable')
            ts = timeseries(elem.Values.Variables, ...
                seconds(elem.Values.Properties.RowTimes - elem.Values.Properties.RowTimes(1)));
        else
            ts = timeseries(double(elem.Values(:)), (0:length(elem.Values(:))-1)');
        end
    elseif isstruct(yout) && isfield(yout, 'signals')
        ts = timeseries(yout.signals(k).values(:), yout.time(:));
    else
        ts = timeseries(yout(:, k), (0:size(yout, 1)-1)');
    end

    t_vec = ts.Time(:);
    d_mat = ts.Data;

    % 单点信号 → 复制到全时间网格
    if length(t_vec) == 1
        interp_data{k} = repmat(double(d_mat(1)), size(time_grid));
        fprintf(' (常量信号)\n');
        continue;
    end

    % 提取标量数据列
    n_t = length(t_vec);
    if size(d_mat, 1) == n_t
        d_vec = double(d_mat(:, 1));
    elseif size(d_mat, 2) == n_t
        d_vec = double(d_mat(1, :)');
    elseif isscalar(d_mat)
        d_vec = repmat(double(d_mat), n_t, 1);
    else
        d_vec = double(d_mat(:));
    end

    % 去重时间点 & 插值
    [t_uniq, idx_u] = unique(t_vec, 'last');
    interp_data{k} = interp1(t_uniq, d_vec(idx_u), time_grid, 'linear', 'extrap');

    fprintf(' 完成 (%d点 → %d点)\n', length(t_vec), length(time_grid));
end

% 解包
out_temp1      = interp_data{1};   % Out           - 节点温度组1
out_temp2      = interp_data{2};   % Out1          - 节点温度组2
out_temp3      = interp_data{3};   % Out2          - 节点温度组3
out_temp4      = interp_data{4};   % Out3          - 节点温度组4
out_torque     = interp_data{5};   % Torque        - 扭矩参考
out_speed      = interp_data{6};   % Speed         - 转速参考
out_hw_flow    = interp_data{7};   % HW_flowrate   - 水套流量
out_hw_temp    = interp_data{8};   % HW_temp       - 水套入口温度
out_vent_flow  = interp_data{9};   % Vent_flowrate - 通风流量
out_vent_temp  = interp_data{10};  % Vent_temp     - 通风入口温度

% ========== 写入 CSV ==========
fprintf('\n写入 CSV: %s ...\n', csv_path);

% 写表头
header = ['time_s,yoke,pm,winding,tooth,' ...
          'torque,speed,HWJ_flowrate,HWJ_inletTemp,' ...
          'Vent_flowrate,Vent_inletTemp'];
fid = fopen(csv_path, 'w');
fprintf(fid, '%s\n', header);
fclose(fid);

% 逐行写入
n_samples = length(time_grid);
rows_written = 0;

for t_idx = 1:n_samples
    data_row = [time_grid(t_idx), ...
                out_temp1(t_idx), out_temp2(t_idx), out_temp3(t_idx), out_temp4(t_idx), ...
                out_torque(t_idx), out_speed(t_idx), out_hw_flow(t_idx), ...
                out_hw_temp(t_idx), out_vent_flow(t_idx), out_vent_temp(t_idx)];

    % 跳过含 NaN 的行
    if any(isnan(data_row))
        warning('t=%.0f: 数据含NaN，跳过', time_grid(t_idx));
        continue;
    end

    writematrix(data_row, csv_path, 'WriteMode', 'append', 'Delimiter', ',');
    rows_written = rows_written + 1;

    % 每500行打印一次进度
    if mod(t_idx, 500) == 0
        fprintf('  进度: %d/%d (%.1f%%)\n', t_idx, n_samples, 100*t_idx/n_samples);
    end
end

fprintf('写入完成: %d 行 (跳过 %d 行)\n', rows_written, n_samples - rows_written);

% ========== 最终报告 ==========
fprintf('\n========== 完成 ==========\n');
fprintf('CSV 路径: %s\n', fullfile(pwd, csv_path));
fprintf('仿真时长: %d s\n', sim_time);
fprintf('数据行数: %d\n', rows_written);
fprintf('总用时: %.1f 秒\n', elapsed);
fprintf('==========================\n');
