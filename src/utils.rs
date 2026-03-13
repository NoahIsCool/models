use tch::Device;
use tch;

pub fn get_device() -> Device{
    if tch::Cuda::is_available(){
        // TODO: what device do I use?
        Device::Cuda(0)
    }
    else{
        Device::Cpu
    }
}
