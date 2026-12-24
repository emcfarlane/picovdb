import GUI from 'lil-gui';

export interface ModelConfig {
	name: string;
	url: string;
	translation: [number, number, number];
	scale: number;
	/** How much light fog of density 1 takes away, per unit of the world. */
	extinction?: number;
}

export interface Controls {
	pause: boolean;
	highDPI: boolean;
	rotation: number;
	resetCamera: () => void;
	debugIterations: boolean;
	/** Rays go through bricks, not the arrays. */
	bricks: boolean;
	model: string;
}

export interface GUIControllers {
	controls: Controls;
	modelController: ReturnType<GUI['add']>;
	pauseController: ReturnType<GUI['add']>;
	cameraController: ReturnType<GUI['add']>;
	highDPIController: ReturnType<GUI['add']>;
	rotationController: ReturnType<GUI['add']>;
	debugController: ReturnType<GUI['add']>;
}

export function initGUI(models: ModelConfig[], initialModelName?: string): GUIControllers {
	const gui = new GUI();

	const controls: Controls = {
		pause: false,
		highDPI: false,
		rotation: 0.0,
		resetCamera: () => { },
		debugIterations: false,
		bricks: true,
		model: initialModelName ?? models[0].name,
	};

	const modelController = gui.add(controls, 'model', models.map(m => m.name)).name('Model');
	const pauseController = gui.add(controls, 'pause').name('Pause');
	const cameraController = gui.add(controls, 'resetCamera').name('Reset Camera');
	const highDPIController = gui.add(controls, 'highDPI').name('High DPI');
	const rotationController = gui.add(controls, 'rotation', 0, 360, 1).name('Rotation');
	const debugController = gui.add(controls, 'debugIterations').name('Debug Iterations');
	gui.add(controls, 'bricks').name('Bricks');

	return { controls, modelController, pauseController, cameraController, highDPIController, rotationController, debugController };
}
