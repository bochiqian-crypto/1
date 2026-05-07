function cfg = load_config(cfg_handle)
% load_config
% Load a configuration struct from a function handle or struct.

if isa(cfg_handle, 'function_handle')
    cfg = cfg_handle();
else
    cfg = cfg_handle;
end
end
