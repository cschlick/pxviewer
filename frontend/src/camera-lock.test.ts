import { manualCameraResetProps } from './live';

const props: any = manualCameraResetProps();
if (typeof props !== 'object' || props === null || Array.isArray(props)) {
    throw new Error('manual camera reset must send a partial props object');
}
if (props.camera?.manualReset !== true) {
    throw new Error('manual camera reset flag missing');
}
if ('cameraClipping' in props) {
    throw new Error('manual camera reset round-trips cameraClipping.radius');
}
console.log('OK (camera lock)');
