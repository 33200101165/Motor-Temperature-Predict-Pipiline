%% Parameters for Control and Simulate Torque of IPMSM in DQ Frame Example

% This example shows how to control the torque in an automotive electrical 
% traction drive that comprises an interior permanent magnet synchronous 
% machine (IPMSM). The example controls and simulates the torque in the 
% rotor direct-quadrature (DQ) reference frame. You can use the DQ 
% reference frame to design the controller and to speed up the simulation. 
% The IPMSM operates in both motoring and generating modes according to 
% the load. An ideal angular velocity source provides the load. The 
% Control subsystem uses an open-loop approach to control the IPMSM torque 
% and a closed-loop approach to control the current. The control algorithm 
% converts the torque request to the relevant current references. The 
% reference DQ voltages feed the IPMSM. The simulation comprises several 
% torque steps in both motor and generator modes.

% Copyright 2024 The MathWorks, Inc.

%% Machine Parameters
Pmax = 35000;      % Maximum power                      [W]
Tmax = 205;        % Maximum torque                     [N*m]
Ld   = 0.00024368; % Stator d-axis inductance           [H]
Lq   = 0.00029758; % Stator q-axis inductance           [H]
L0   = 0.00012184; % Stator zero-sequence inductance    [H]
Rs   = 0.010087;   % Stator resistance per phase        [Ohm]
psim = 0.04366;    % Permanent magnet flux linkage      [Wb]
p    = 8;          % Number of pole pairs
Jm   = 0.1234;     % Rotor inertia                      [Kg*m^2]

%% High-Voltage System Parameters
Vnom = 325;        % Nominal DC voltage     [V] 

% Iron Losses
% losses_oc = [4, 10, 0]; % Open-circuit iron losses, [P_hysteresis P_eddy P_excess] (W)
% losses_sc = [2, 5, 0];  % Short-circuit iron losses, [P_hysteresis P_eddy P_excess] (W)
% f_losses  = 100; % Electrical frequency at which losses determined (Hz)
% Isc_losses = 200; % Short-circuit RMS current for short-circuit iron losses (A)
losses_oc = [3, 8, 0]; % Open-circuit iron losses, [P_hysteresis P_eddy P_excess] (W)
losses_sc = [1, 3, 0];  % Short-circuit iron losses, [P_hysteresis P_eddy P_excess] (W)
f_losses  = 100; % Electrical frequency at which losses determined (Hz)
Isc_losses = 100; % Short-circuit RMS current for short-circuit iron losses (A)

% Temperature Dependence
alpha = 3.93e-3;     % Resistance temperature coefficient (1/K)
alpha_flux = -0.001; % Permanent magnet flux temperature coefficient (1/K)
Tmeas = 298.15;      % Measurement temperature (K)

% Thermal Port
% stator_thermal_mass = 150; % Thermal mass for each stator winding (J/K)
% rotor_thermal_mass = 100;  % Rotor thermal mass (J/K)
% Rm_percent_rotor = 100;     % Percentage of main flux path iron losses associated with the rotor
% Rd_percent_rotor = 50;     % Percentage of cross-tooth flux path iron losses associated with the rotor
stator_thermal_mass = 100; % Thermal mass for each stator winding (J/K)
rotor_thermal_mass = 200;  % Rotor thermal mass (J/K)
Rm_percent_rotor = 90;     % Percentage of main flux path iron losses associated with the rotor
Rd_percent_rotor = 30;     % Percentage of cross-tooth flux path iron losses associated with the rotor
%% Control Parameters
Ts   = 1e-4;       % Fundamental sample time               [s]

Kp_id = 0.8779;     % Proportional gain id controller
Ki_id = 710.3004;   % Integrator gain id controller
Kp_iq = 1.0744;     % Proportional gain iq controller
Ki_iq = 1.0615e+03; % Integrator gain iq controller

%% Zero-Cancellation Transfer Functions
numd_id = Ts/(Kp_id/Ki_id);
dend_id = [1 (Ts-(Kp_id/Ki_id))/(Kp_id/Ki_id)];
numd_iq = Ts/(Kp_iq/Ki_iq);
dend_iq = [1 (Ts-(Kp_iq/Ki_iq))/(Kp_iq/Ki_iq)];

%% Current references
load IPMSM35kWCurrentReferences;
